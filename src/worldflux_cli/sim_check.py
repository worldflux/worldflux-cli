"""Zero-dependency Sim-to-Real config, URDF/MJCF joint-order, dt/kp/kd, and ONNX shape guard."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import re
import struct
from typing import Any
import xml.etree.ElementTree as ET

from .onnx_inspector import OnnxInspectReport, inspect_onnx_bytes


_MAX_SIM_XML_BYTES = 16 * 1024 * 1024
_XML_DTD_ENTITY_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _round_hu(value: float, ndigits: int) -> float:
    num = float(value) if math.isfinite(float(value)) else 0.0
    if abs(num) >= 1e20:
        out = round(num, max(0, ndigits))
        return 0.0 if out == 0.0 else out
    q = Decimal(10) ** (-ndigits)
    res = float(Decimal(str(num)).quantize(q, rounding=ROUND_HALF_UP))
    return 0.0 if res == 0.0 else res


def _json_num(value: float, ndigits: int = 4) -> int | float:
    r = _round_hu(value, ndigits)
    return int(r) if float(r).is_integer() else r


def _strip_yaml_comment_stateful(line: str, quote: str | None = None) -> str:
    """Strip `#` comments only outside quotes using explicit cursor stepping for '' and \\\" escapes."""
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote:
            if quote == '"':
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    quote = None
                i += 1
                continue
            # Single-quoted YAML string: doubled '' is an escaped literal quote.
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            return line[:i]
        i += 1
    return line


def _strip_yaml_comment(line: str) -> str:
    return _strip_yaml_comment_stateful(line, None)


def _split_key_value(text: str, sep_char: str = ":") -> tuple[str, bool, str]:
    """Split `key <sep> value` ignoring separators inside quotes or nested brackets."""
    quote = ""
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            if quote == '"':
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    quote = ""
                i += 1
                continue
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth = max(0, depth - 1)
        elif ch == sep_char and depth == 0:
            return text[:i], True, text[i + 1 :]
        i += 1
    return text, False, ""


def _split_values(text: str) -> list[str]:
    """Split one inline list or mapping, keeping quoted and nested values intact."""
    fields, start = [], 0
    quote, depth = "", 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            if quote == '"':
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    quote = ""
                i += 1
                continue
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "[{":
            depth += 1
            if depth > 64:
                raise ValueError("Config nesting exceeds 64 levels.")
        elif ch in "]}":
            depth -= 1
        elif ch == "," and not depth:
            fields.append(text[start:i])
            start = i + 1
        i += 1
    if depth or quote:
        raise ValueError("Unbalanced inline config value.")
    if text[start:].strip():
        fields.append(text[start:])
    return fields


def _parse_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in ("'", '"'):
        if len(s) < 2 or s[-1] != s[0]:
            raise ValueError("Unclosed quoted config value.")
        return json.loads(s) if s[0] == '"' else s[1:-1].replace("''", "'")
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", "~"):
        return None
    if s.startswith("[") and s.endswith("]"):
        return [_parse_yaml_scalar(part) for part in _split_values(s[1:-1])]
    if s.startswith("{") and s.endswith("}"):
        out: dict[str, Any] = {}
        for field in _split_values(s[1:-1]):
            name, has_sep, value = _split_key_value(field, ":")
            key = _parse_yaml_scalar(name) if name.strip()[:1] in ("'", '"') else name.strip()
            if not has_sep or not isinstance(key, str) or not key or key in out:
                raise ValueError(f"Invalid or duplicate inline config key: {key!r}")
            out[key] = _parse_yaml_scalar(value)
        return out
    if s.startswith(("[", "{", "&", "*", "!")):
        raise ValueError("Unsupported inline config syntax. Use explicit values or JSON.")
    # Linear-time numeric check (avoids catastrophic regex backtracking and rejects '--1'/'²').
    if len(s) <= 64:
        if re.fullmatch(r"[+-]?[0-9]+", s):
            return int(s)
        try:
            num = float(s)
            if math.isfinite(num) and any(c.isdigit() for c in s) and not any(c.isspace() for c in s) and "_" not in s:
                return num
        except ValueError:
            pass
    return s


def _flow_bracket_scan(text: str, quote: str | None, stack: list[str]) -> tuple[str | None, bool]:
    """Track typed [] / {} bracket stack across YAML lines, ignoring quoted text and escapes."""
    matching = {"]": "[", "}": "{"}
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            if quote == '"':
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    quote = None
                i += 1
                continue
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch in ("[", "{"):
            stack.append(ch)
            if len(stack) > 64:
                raise ValueError("Config nesting exceeds 64 levels.")
        elif ch in ("]", "}"):
            if not stack or stack[-1] != matching[ch]:
                return quote, True
            stack.pop()
        i += 1
    return quote, False


def _parse_simple_yaml(text: str, *, toml: bool = False) -> dict[str, Any]:
    """Zero-dependency subset with explicit mappings, multi-line flow lists/maps, scalar lists and simple TOML tables."""
    lines: list[tuple[int, str, int]] = []
    pending_indent = 0
    pending_parts: list[str] = []
    pending_line = 0
    flow_stack: list[str] = []
    flow_quote: str | None = None
    for number, raw_line in enumerate(text.splitlines(), 1):
        cleaned = _strip_yaml_comment_stateful(raw_line, flow_quote if pending_parts else None).rstrip()
        if not cleaned.strip():
            continue
        if not pending_parts and (not toml and cleaned.strip() in ("---", "...")):
            continue
        if cleaned.lstrip(" ").startswith("\t"):
            raise ValueError(f"Tab indentation on line {number}.")
        if pending_parts:
            piece = cleaned.strip()
            flow_quote, bad_close = _flow_bracket_scan(piece, flow_quote, flow_stack)
            if bad_close:
                raise ValueError(f"Unmatched or mismatched closing bracket on line {number}.")
            pending_parts.append(piece)
            if not flow_stack and flow_quote is None:
                lines.append((pending_indent, " ".join(pending_parts), pending_line))
                pending_parts = []
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")
        if not toml:
            stack_probe: list[str] = []
            q_after, bad_close = _flow_bracket_scan(stripped, None, stack_probe)
            if bad_close:
                raise ValueError(f"Unmatched or mismatched closing bracket on line {number}.")
            if stack_probe:
                pending_indent = indent
                pending_parts = [stripped]
                pending_line = number
                flow_stack = stack_probe
                flow_quote = q_after
                continue
        lines.append((indent, stripped, number))
    if pending_parts:
        raise ValueError(f"Unclosed flow collection starting on line {pending_line}.")

    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    tables: set[str] = set()
    for idx, (indent, content, number) in enumerate(lines):
        if toml:
            if content.startswith("["):
                if not re.fullmatch(r"\[[\w-]+(?:\.[\w-]+)*\]", content) or content in tables:
                    raise ValueError(f"Unsupported or repeated TOML table on line {number}.")
                tables.add(content)
                parent = root
                for part in content[1:-1].split("."):
                    parent = parent.setdefault(part, {})
                    if not isinstance(parent, dict):
                        raise ValueError(f"TOML table conflicts with a value on line {number}.")
                stack = [(-1, parent)]
                continue
        else:
            while len(stack) > 1 and indent <= stack[-1][0]:
                if indent == stack[-1][0] and isinstance(stack[-1][1], list) and content.startswith("- "):
                    break
                stack.pop()
        parent = stack[-1][1]
        if not toml and content.startswith("- "):
            if not isinstance(parent, list):
                raise ValueError(f"Unexpected list on line {number}.")
            parent.append(_parse_yaml_scalar(content[2:]))
            continue

        key_raw, has_sep, val_raw = _split_key_value(content, "=" if toml else ":")
        key_s = key_raw.strip()
        key = key_s[1:-1] if len(key_s) >= 2 and key_s[0] == key_s[-1] and key_s[0] in ("'", '"') else key_s
        if not has_sep or not key or not isinstance(parent, dict) or (toml and "." in key):
            raise ValueError(f"Unsupported config syntax on line {number}.")
        if key in parent:
            raise ValueError(f"Duplicate config key {key!r} on line {number}.")
        if val_raw.strip():
            parent[key] = _parse_yaml_scalar(val_raw)
        elif toml:
            raise ValueError(f"Missing TOML value on line {number}.")
        else:
            if len(stack) >= 64:
                raise ValueError("Config nesting exceeds 64 levels.")
            is_list = (idx + 1 < len(lines) and lines[idx + 1][0] >= indent
                       and lines[idx + 1][1].startswith("- "))
            child: Any = [] if is_list else {}
            parent[key] = child
            stack.append((indent, child))
    return root


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON config key {key!r}.")
        out[key] = value
    return out


def _deep_find_values(obj: Any, target_keys: set[str]) -> list[Any]:
    out: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in target_keys:
                out.append(v)
            if isinstance(v, (dict, list)):
                out.extend(_deep_find_values(v, target_keys))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                out.extend(_deep_find_values(item, target_keys))
    return out


def _as_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        return float(v) if math.isfinite(v) else None
    except OverflowError:
        return None


def _extract_numeric_list_or_map(vals: list[Any]) -> list[float]:
    out: list[float] = []
    for item in vals:
        if isinstance(item, list):
            nums = [_as_float(x) for x in item]
            if nums and all(n is not None for n in nums):
                return [float(n) for n in nums if n is not None]
        elif isinstance(item, dict):
            nums = [_as_float(v) for v in item.values()]
            if nums and all(n is not None for n in nums):
                return [float(n) for n in nums if n is not None]
        else:
            f = _as_float(item)
            if f is not None:
                out.append(f)
    return out


def _validate_joint_limit_entry(entry: dict[str, Any]) -> str | None:
    lo = entry.get("lower")
    hi = entry.get("upper")
    vel = entry.get("velocity")
    eff = entry.get("effort")
    if lo is not None and hi is not None and float(lo) > float(hi):
        return f"lower ({lo}) > upper ({hi})"
    if vel is not None and float(vel) < 0.0:
        return f"negative velocity ({vel})"
    if eff is not None and float(eff) < 0.0:
        return f"negative effort ({eff})"
    return None


_MJCF_ACTUATOR_TAGS: frozenset[str] = frozenset(
    {
        "general",
        "motor",
        "position",
        "velocity",
        "intvelocity",
        "damper",
        "cylinder",
        "muscle",
        "adhesion",
    }
)
_MJCF_TRANSMISSION_ATTRS: tuple[str, ...] = (
    "joint",
    "jointinparent",
    "tendon",
    "site",
    "body",
    "cranksite",
    "slidersite",
    "refsite",
)
_MAX_XML_DEPTH = 64
_MAX_XML_NODES = 100_000
_MAX_DEFAULT_CLASSES = 4_096


def _apply_mjcf_actuator_shortcut(base: dict[str, str], elem_tag: str, attrib: dict[str, str]) -> dict[str, str]:
    """Normalize an MJCF actuator shortcut element onto a single shared actuator defaults object."""
    merged = dict(base)
    # R2-H01: never keep stale shortcut kp/kv attributes after shortcut normalization.
    def _first_float(raw: str | None, fallback: str) -> str:
        if not raw:
            return fallback
        toks = raw.split()
        return toks[0] if toks else fallback

    prev_kp = attrib.get("kp") or _first_float(merged.get("gainprm"), "1")
    prev_kv = attrib.get("kv")
    if prev_kv is None:
        bt = merged.get("biasprm", "").split()
        if len(bt) >= 3:
            try:
                prev_kv = str(-float(bt[2]))
            except ValueError:
                prev_kv = "0"
        else:
            prev_kv = "0"

    merged.pop("kp", None)
    merged.pop("kv", None)
    if elem_tag == "motor":
        merged["dyntype"] = "none"
        merged["gaintype"] = "fixed"
        merged["biastype"] = "none"
        merged["gainprm"] = "1 0 0"
        merged["biasprm"] = "0 0 0"
        merged.update(attrib)
    elif elem_tag == "position":
        kp = attrib.get("kp", prev_kp)
        kv = attrib.get("kv", prev_kv)
        merged["dyntype"] = attrib.get("dyntype", "none")
        merged["gaintype"] = "fixed"
        merged["biastype"] = "affine"
        merged["gainprm"] = attrib.get("gainprm", f"{kp} 0 0")
        merged["biasprm"] = attrib.get("biasprm", f"0 -{kp} -{kv}")
        merged.update(attrib)
        merged.pop("kp", None)
        merged.pop("kv", None)
    elif elem_tag == "velocity":
        kv = attrib.get("kv", prev_kv if prev_kv != "0" else "1")
        merged["dyntype"] = attrib.get("dyntype", "none")
        merged["gaintype"] = "fixed"
        merged["biastype"] = "affine"
        merged["gainprm"] = attrib.get("gainprm", f"{kv} 0 0")
        merged["biasprm"] = attrib.get("biasprm", f"0 0 -{kv}")
        merged.update(attrib)
        merged.pop("kp", None)
        merged.pop("kv", None)
    elif elem_tag == "intvelocity":
        kp = attrib.get("kp", prev_kp)
        kv = attrib.get("kv", prev_kv)
        merged["dyntype"] = "integrator"
        merged["gaintype"] = "fixed"
        merged["biastype"] = "affine"
        merged["gainprm"] = attrib.get("gainprm", f"{kp} 0 0")
        merged["biasprm"] = attrib.get("biasprm", f"0 -{kp} -{kv}")
        merged.update(attrib)
        merged.pop("kp", None)
        merged.pop("kv", None)
    elif elem_tag == "damper":
        kv = attrib.get("kv", prev_kv if prev_kv != "0" else "1")
        merged["dyntype"] = "none"
        merged["gaintype"] = "fixed"
        merged["biastype"] = "none"
        merged["gainprm"] = attrib.get("gainprm", f"0 0 -{kv}")
        merged["biasprm"] = attrib.get("biasprm", "0 0 0")
        merged.update(attrib)
        merged.pop("kp", None)
        merged.pop("kv", None)
    else:
        # general, cylinder, muscle, adhesion: apply explicit attributes directly;
        # clear stale kp/kv so explicit biasprm/gainprm always wins (R2-H01).
        merged.update(attrib)
        if "gainprm" in attrib and "kp" not in attrib:
            merged.pop("kp", None)
        if "biasprm" in attrib and "kv" not in attrib:
            merged.pop("kv", None)
    merged["_tag"] = elem_tag
    return merged


def _mjcf_resolve_elements(
    root: ET.Element, issues: list[tuple[str, str, str]]
) -> tuple[list[ET.Element], list[ET.Element]]:
    """Resolve joint and actuator defaults iteratively using MuJoCo's single shared actuator object."""
    def tag(node: ET.Element) -> str:
        return node.tag.lower().split("}")[-1]

    joint_defaults: dict[str, dict[str, str]] = {"main": {}}
    actuator_defaults: dict[str, dict[str, str]] = {"main": {}}
    default_roots = [node for node in root if tag(node) == "default"]

    # Iterative DFS over <default> tree with depth, class count, and node count bounds (M-01, M-03).
    node_budget = 0
    for droot in default_roots:
        if "class" in droot.attrib and droot.attrib["class"] != "main":
            issues.append(
                ("SR00", "default.class", f"top-level MJCF default class cannot be renamed to {droot.attrib['class']!r}")
            )
            continue
        stack: list[tuple[ET.Element, str, dict[str, str], dict[str, str], int, bool]] = [
            (droot, "main", dict(joint_defaults["main"]), dict(actuator_defaults["main"]), 1, True)
        ]
        while stack:
            cur, cname, j_inh, a_inh, depth, is_top = stack.pop()
            node_budget += 1
            if node_budget > _MAX_XML_NODES:
                issues.append(("SR00", "xml.nodes", "MJCF XML node count exceeds safety limit"))
                return [], []
            if depth > _MAX_XML_DEPTH:
                issues.append(("SR00", "xml.depth", "MJCF <default> nesting depth exceeds safety limit"))
                return [], []
            if not cname:
                issues.append(("SR00", "default.class", "missing MJCF defaults class name"))
                continue
            if not is_top:
                if cname in joint_defaults:
                    issues.append(("SR00", "default.class", f"duplicate MJCF defaults class {cname!r}"))
                    continue
                if len(joint_defaults) >= _MAX_DEFAULT_CLASSES:
                    issues.append(("SR00", "default.class", "MJCF defaults class count exceeds safety limit"))
                    return [], []
            j_attrs = dict(j_inh)
            a_attrs = dict(a_inh)
            nested_defaults: list[ET.Element] = []
            for child in cur:
                ctag = tag(child)
                if ctag == "joint":
                    j_attrs.update(child.attrib)
                elif ctag in _MJCF_ACTUATOR_TAGS:
                    a_attrs = _apply_mjcf_actuator_shortcut(a_attrs, ctag, child.attrib)
                elif ctag == "default":
                    nested_defaults.append(child)
            joint_defaults[cname] = j_attrs
            actuator_defaults[cname] = a_attrs
            for child in reversed(nested_defaults):
                stack.append((child, child.get("class", ""), j_attrs, a_attrs, depth + 1, False))

    actual_joints: list[ET.Element] = []
    # Iterative DFS over worldbody/body/frame with depth and node bounds (M-03).
    v_stack: list[tuple[ET.Element, str, int]] = [(root, "main", 0)]
    while v_stack:
        cur, active, depth = v_stack.pop()
        node_budget += 1
        if node_budget > _MAX_XML_NODES:
            issues.append(("SR00", "xml.nodes", "MJCF XML node count exceeds safety limit"))
            return [], []
        if depth > _MAX_XML_DEPTH:
            issues.append(("SR00", "xml.depth", "MJCF body nesting depth exceeds safety limit"))
            return [], []
        kind = tag(cur)
        if kind in ("include", "attach", "replicate"):
            issues.append(("SR00", kind, "expand the model before checking"))
            continue
        if kind in ("body", "worldbody", "frame"):
            active = cur.get("childclass", active)
        if kind == "joint":
            name = cur.get("class", active)
            if name not in joint_defaults:
                issues.append(("SR00", "joint.class", f"unknown defaults class {name!r}"))
            actual_joints.append(ET.Element("joint", {**joint_defaults.get(name, {}), **cur.attrib}))
        elif kind in ("mujoco", "body", "worldbody", "frame"):
            for child in reversed(list(cur)):
                v_stack.append((child, active, depth + 1))

    # Scan ALL <actuator> sections in document order (H-02).
    actual_actuators: list[ET.Element] = []
    for act_section in (c for c in list(root) if tag(c) == "actuator"):
        for act in list(act_section):
            act_tag = tag(act)
            if act_tag not in _MJCF_ACTUATOR_TAGS:
                issues.append(("SR00", "actuator.tag", f"unsupported MJCF actuator element <{act_tag}>"))
                continue
            explicit_class = act.attrib.get("class")
            if explicit_class is not None:
                if explicit_class not in actuator_defaults:
                    issues.append(("SR00", "actuator.class", f"unknown defaults class {explicit_class!r}"))
                act_class = explicit_class
            else:
                act_class = "main"
            base = actuator_defaults.get(act_class, {})
            merged = _apply_mjcf_actuator_shortcut(base, act_tag, act.attrib)
            merged.pop("_tag", None)
            actual_actuators.append(ET.Element(act_tag, merged))

    return actual_joints, actual_actuators


def _mjcf_joints(root: ET.Element, issues: list[tuple[str, str, str]]) -> list[ET.Element]:
    """Resolve joint defaults using explicit class, nearest childclass, then the root class."""
    joints, _ = _mjcf_resolve_elements(root, issues)
    return joints


def _parse_xml_robotics_model(text: str, file_name: str) -> dict[str, Any]:
    if len(text.encode("utf-8", errors="ignore")) > _MAX_SIM_XML_BYTES:
        raise ValueError(f"XML model {file_name} exceeds 16 MiB safety limit.")
    if _XML_DTD_ENTITY_RE.search(text):
        raise ValueError(f"XML DTD/ENTITY declarations are forbidden in {file_name}.")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML in {file_name}: {exc}") from exc
    tag_low = root.tag.lower().split("}")[-1]
    joints: list[str] = []
    limits: list[float] = []
    joint_limits: list[dict[str, Any]] = []
    invalid_joint_limits: list[dict[str, Any]] = []
    issues: list[tuple[str, str, str]] = []
    non_finite_gains = 0
    physics_dt: float | None = None
    kp_vals: list[float] = []
    kd_vals: list[float] = []

    if tag_low == "robot":
        fmt = "URDF"
        # Only direct child <joint> elements of <robot> (handles XML namespaces; ignores <ros2_control>/<transmission>).
        for j in list(root):
            if j.tag.lower().split("}")[-1] != "joint":
                continue
            jtype = (j.attrib.get("type") or "").strip().lower()
            jname = (j.attrib.get("name") or "").strip()
            if jtype in ("fixed", "floating"):
                continue
            if any(c.tag.lower().split("}")[-1] == "mimic" for c in list(j)):
                continue
            if not jname:
                issues.append(("SR02", "joint.name", "missing actuated URDF joint name"))
                continue
            joints.append(jname)
            entry: dict[str, Any] = {
                "name": jname,
                "lower": None,
                "upper": None,
                "velocity": None,
                "effort": None,
            }
            lim = next((c for c in list(j) if c.tag.lower().split("}")[-1] == "limit"), None)
            if lim is not None:
                for attr in ("lower", "upper", "velocity", "effort"):
                    raw_l = lim.attrib.get(attr)
                    if raw_l is not None:
                        try:
                            val = float(raw_l)
                            if not math.isfinite(val):
                                raise ValueError("non-finite")
                            entry[attr] = val
                            if attr in ("lower", "upper") and jtype in ("revolute", "continuous"):
                                limits.append(abs(val))
                        except ValueError:
                            invalid_joint_limits.append({"name": jname, "reason": f"invalid {attr}"})
            err_msg = _validate_joint_limit_entry(entry)
            if err_msg is not None:
                invalid_joint_limits.append({"name": jname, "reason": err_msg})
            joint_limits.append(entry)
    elif tag_low == "mujoco":
        fmt = "MJCF XML"
        compiler = next((c for c in root if c.tag.lower().split("}")[-1] == "compiler"), None)
        angle = (compiler.attrib.get("angle", "degree") if compiler is not None else "degree").lower()
        if angle not in ("radian", "degree"):
            issues.append(("SR04", "compiler.angle", "expected degree or radian"))
        opt = next((e for e in root.iter() if e.tag.lower().split("}")[-1] == "option"), None)
        if opt is not None and "timestep" in opt.attrib:
            try:
                tval = float(opt.attrib["timestep"])
                if not math.isfinite(tval):
                    raise ValueError("non-finite")
                physics_dt = tval
            except ValueError:
                issues.append(("SR01", "option.timestep", "expected a finite positive number"))
        model_joints, resolved_actuators = _mjcf_resolve_elements(root, issues)
        actuator_joints: list[str] = []
        non_joint_actuators: int = 0
        actuator_records: list[dict[str, Any]] = []
        passive_damping_by_joint: dict[str, float] = {}
        for j in model_joints:
            jname_d = (j.attrib.get("name") or "").strip()
            if "damping" in j.attrib:
                try:
                    dv = float(j.attrib["damping"])
                    if not math.isfinite(dv):
                        non_finite_gains += 1
                    elif jname_d:
                        passive_damping_by_joint[jname_d] = dv
                except ValueError:
                    non_finite_gains += 1

        # R3-M01: resolve <default><tendon .../></default> damping alongside <tendon><fixed .../>.
        tendon_defaults: dict[str, dict[str, str]] = {"main": {}}
        td_node_budget = 0
        for droot in (n for n in root if n.tag.lower().split("}")[-1] == "default"):
            if "class" in droot.attrib and droot.attrib["class"] != "main":
                continue
            td_stack: list[tuple[ET.Element, str, dict[str, str], int]] = [
                (droot, "main", dict(tendon_defaults["main"]), 1)
            ]
            while td_stack:
                dnode, dcname, td_inh, td_depth = td_stack.pop()
                td_node_budget += 1
                if td_node_budget > _MAX_XML_NODES or td_depth > _MAX_XML_DEPTH:
                    break
                td_cur = dict(td_inh)
                nested_td: list[ET.Element] = []
                for dc in dnode:
                    dtag = dc.tag.lower().split("}")[-1]
                    if dtag == "tendon":
                        td_cur.update(dc.attrib)
                    elif dtag == "default":
                        nested_td.append(dc)
                if dcname:
                    tendon_defaults[dcname] = td_cur
                for dc in reversed(nested_td):
                    td_stack.append((dc, dc.get("class", ""), td_cur, td_depth + 1))

        # Parse fixed-tendon -> constituent joint names & tendon damping (R3-M01).
        tendon_joints: dict[str, list[str]] = {}
        tendon_damping: dict[str, float] = {}
        for tsec in (c for c in list(root) if c.tag.lower().split("}")[-1] == "tendon"):
            for telem in list(tsec):
                tname = (telem.attrib.get("name") or "").strip()
                if not tname:
                    continue
                tcls = telem.attrib.get("class") or "main"
                t_eff = {**tendon_defaults.get(tcls, {}), **telem.attrib}
                if "damping" in t_eff:
                    try:
                        tdv = float(t_eff["damping"])
                        if not math.isfinite(tdv):
                            non_finite_gains += 1
                        else:
                            tendon_damping[tname] = tdv
                    except ValueError:
                        non_finite_gains += 1
                tj_list = [
                    (jc.attrib.get("joint") or "").strip()
                    for jc in list(telem)
                    if jc.tag.lower().split("}")[-1] == "joint" and (jc.attrib.get("joint") or "").strip()
                ]
                if tj_list:
                    tendon_joints[tname] = tj_list

        def _parse_finite_floats(raw: str) -> list[float] | None:
            toks = raw.split()
            vals: list[float] = []
            for t in toks:
                try:
                    fv = float(t)
                except ValueError:
                    return None
                if not math.isfinite(fv):
                    return None
                vals.append(fv)
            return vals

        _NUM_ATTRS = (
            "kp", "kv", "gainprm", "biasprm", "dynprm", "ctrlrange", "forcerange", "gear",
            "force", "area", "diameter", "dampratio", "timeconst", "lengthrange", "range",
            "scale", "lmin", "lmax", "vmax", "fpmax", "fvmax",
        )
        for act in resolved_actuators:
            act_tag = act.tag.lower().split("}")[-1]
            act_name = (act.attrib.get("name") or "").strip() or act_tag
            jref = (act.attrib.get("joint") or "").strip()
            tref = (act.attrib.get("tendon") or "").strip()
            other_tx = [a for a in _MJCF_TRANSMISSION_ATTRS if a != "joint" and (act.attrib.get(a) or "").strip()]
            if jref:
                if jref not in actuator_joints:
                    actuator_joints.append(jref)
            elif other_tx:
                non_joint_actuators += 1
            # Validate ALL numeric attributes unconditionally regardless of biastype (R2-H02).
            for num_attr in _NUM_ATTRS:
                if num_attr in act.attrib:
                    parsed_nums = _parse_finite_floats(act.attrib[num_attr])
                    if parsed_nums is None:
                        non_finite_gains += 1
            biastype = (act.attrib.get("biastype") or "").strip().lower()
            gaintype = (act.attrib.get("gaintype") or "").strip().lower()
            eff_kp: float | None = None
            eff_kv: float | None = None
            has_dampratio = False
            if "dampratio" in act.attrib:
                dr = _parse_finite_floats(act.attrib["dampratio"])
                if dr and len(dr) == 1 and dr[0] > 0.0:
                    has_dampratio = True
            if "kp" in act.attrib:
                kp_nums = _parse_finite_floats(act.attrib["kp"])
                if kp_nums and len(kp_nums) == 1:
                    eff_kp = kp_nums[0]
            if "kv" in act.attrib:
                kv_nums = _parse_finite_floats(act.attrib["kv"])
                if kv_nums and len(kv_nums) == 1:
                    eff_kv = kv_nums[0]
            if biastype == "affine" and "biasprm" in act.attrib:
                bvals = _parse_finite_floats(act.attrib["biasprm"])
                if bvals is not None:
                    if len(bvals) >= 2 and bvals[1] > 0.0:
                        issues.append(
                            ("SR03", f"actuator.{act_name}.biasprm", f"unstable positive position feedback (biasprm[1]={bvals[1]})")
                        )
                    if len(bvals) >= 3 and bvals[2] > 0.0:
                        issues.append(
                            ("SR03", f"actuator.{act_name}.biasprm", f"unstable positive velocity feedback (biasprm[2]={bvals[2]})")
                        )
                    if eff_kv is None and len(bvals) >= 3:
                        eff_kv = -bvals[2]
                    # R2-H02: infer effective stiffness from negative biasprm[1] even when gainprm is omitted.
                    if eff_kp is None and len(bvals) >= 2 and bvals[1] < 0.0:
                        eff_kp = -bvals[1]
            if eff_kp is None and act_tag in ("position", "intvelocity") and gaintype == "fixed" and "gainprm" in act.attrib:
                gvals = _parse_finite_floats(act.attrib["gainprm"])
                if gvals:
                    eff_kp = gvals[0]
            if eff_kp is None and biastype == "affine" and act_tag == "general" and gaintype in ("", "fixed") and "gainprm" in act.attrib:
                gvals = _parse_finite_floats(act.attrib["gainprm"])
                if gvals and len(gvals) >= 1 and "biasprm" in act.attrib:
                    bvals = _parse_finite_floats(act.attrib["biasprm"])
                    if bvals and len(bvals) >= 2 and bvals[1] < 0.0:
                        eff_kp = gvals[0]
            if eff_kp is not None:
                kp_vals.append(eff_kp)
            if eff_kv is not None:
                kd_vals.append(eff_kv)
            pdamp: float | None = None
            if jref:
                pdamp = passive_damping_by_joint.get(jref)
            elif tref:
                td_own = tendon_damping.get(tref, 0.0)
                td_vals = [passive_damping_by_joint.get(tj, 0.0) for tj in tendon_joints.get(tref, ())]
                td_total = td_own + sum(td_vals)
                if td_total > 0.0:
                    pdamp = td_total
            actuator_records.append(
                {
                    "name": act_name,
                    "tag": act_tag,
                    "joint": jref or None,
                    "tendon": tref or None,
                    "kp": eff_kp,
                    "kv": eff_kv,
                    "has_dampratio": has_dampratio,
                    "passive_damping": pdamp,
                }
            )
        if actuator_joints:
            joints = actuator_joints
        elif not non_joint_actuators:
            for j in model_joints:
                jname = (j.attrib.get("name") or "").strip()
                if jname and (j.attrib.get("type") or "").lower() != "free":
                    joints.append(jname)
        else:
            # Non-joint-only actuators (tendon/site/body): keep joints empty rather than fabricating order (M-02).
            joints = []
        # R2-M02: action_dim is the resolved actuator count independently of joint-order mapping.
        mj_action_dim: int | None = len(resolved_actuators) if resolved_actuators else (len(joints) if joints else None)
        mj_joint_lim_map: dict[str, dict[str, Any]] = {}
        for j in model_joints:
            jname = (j.attrib.get("name") or "").strip()
            lo: float | None = None
            hi: float | None = None
            rng = (j.attrib.get("range") or "").strip()
            if rng:
                toks = rng.split()
                parsed_toks: list[float] = []
                angular = j.attrib.get("type", "hinge").lower() in ("hinge", "ball")
                for tok in toks:
                    try:
                        tv = float(tok)
                        if math.isfinite(tv):
                            if angular:
                                if angle == "degree":
                                    tv = math.radians(tv)
                                limits.append(abs(tv))
                            parsed_toks.append(tv)
                    except ValueError:
                        pass
                if len(toks) == len(parsed_toks) == 2:
                    lo, hi = parsed_toks[0], parsed_toks[1]
                else:
                    invalid_joint_limits.append({"name": jname, "reason": "expected two finite range bounds"})
            if jname and (j.attrib.get("type") or "").lower() != "free":
                entry = {
                    "name": jname,
                    "lower": lo,
                    "upper": hi,
                    "velocity": None,
                    "effort": None,
                }
                err_msg = _validate_joint_limit_entry(entry)
                if err_msg is not None:
                    invalid_joint_limits.append({"name": jname, "reason": err_msg})
                mj_joint_lim_map[jname] = entry
        for jname in joints:
            if actuator_joints and jname not in mj_joint_lim_map:
                issues.append(("SR02", "actuator.joint", f"unknown joint {jname!r}"))
            joint_limits.append(
                mj_joint_lim_map.get(
                    jname,
                    {"name": jname, "lower": None, "upper": None, "velocity": None, "effort": None},
                )
            )
    else:
        raise ValueError(f"Unsupported XML root <{root.tag}> in {file_name}; expected <robot> (URDF) or <mujoco> (MJCF).")

    return {
        "file_name": file_name,
        "format": fmt,
        "issues": issues,
        "physics_dt": physics_dt,
        "decimation": None,
        "control_hz": None,
        "joints": joints,
        "joint_limits": joint_limits,
        "invalid_joint_limits": invalid_joint_limits,
        "non_finite_gains": non_finite_gains,
        "kp": kp_vals,
        "kd": kd_vals,
        "actuators": actuator_records if tag_low == "mujoco" else [],
        "action_scale": None,
        "angle_unit": "rad" if limits else None,
        "obs_dim": None,
        "action_dim": mj_action_dim if tag_low == "mujoco" else (len(joints) if joints else None),
        "max_limit": max(limits) if limits else None,
    }


def parse_sim_artifact(text: str | None = None, *, file_name: str, raw_bytes: bytes | None = None) -> dict[str, Any]:
    """Read JSON, YAML/TOML subsets, URDF or MJCF. Preserve the UTF-8 source identity."""
    if text is None:
        if raw_bytes is None:
            raise ValueError(f"No content provided for {file_name}")
        text = raw_bytes.decode("utf-8-sig")
    text = text.removeprefix("\ufeff")
    source = text.encode("utf-8")
    if len(source) > _MAX_SIM_XML_BYTES:
        raise ValueError(f"Config {file_name} exceeds 16 MiB safety limit.")
    try:
        artifact = _parse_sim_text(text.strip(), file_name)
    except RecursionError as exc:
        raise ValueError(f"Excessive nesting in {file_name}.") from exc
    artifact["source_sha256"] = hashlib.sha256(source).hexdigest()
    return artifact


def _parse_sim_text(stripped: str, file_name: str) -> dict[str, Any]:
    lower_name = file_name.lower()
    if stripped.startswith("<") or lower_name.endswith((".urdf", ".xml")):
        return _parse_xml_robotics_model(stripped, file_name)
    if stripped.startswith("{") or lower_name.endswith(".json"):
        parsed_obj = json.loads(stripped, object_pairs_hook=_unique_object)
        if not isinstance(parsed_obj, dict):
            raise ValueError(f"Expected JSON object in {file_name}.")
        fmt = "JSON Config"
    else:
        toml = lower_name.endswith(".toml")
        parsed_obj = _parse_simple_yaml(stripped, toml=toml)
        fmt = "TOML Config" if toml else "YAML Config"

    issues: list[tuple[str, str, str]] = []

    def number(
        field: str, names: set[str], *, integer: bool = False, fallback: set[str] | None = None,
    ) -> float | None:
        values = _deep_find_values(parsed_obj, names)
        if not values and fallback:
            values = _deep_find_values(parsed_obj, fallback)
        valid = []
        for value in values:
            n = _as_float(value)
            if n is None or n <= 0 or (integer and (not n.is_integer() or n > 2**53 - 1)):
                expected = "positive integer" if integer else "finite positive number"
                code = "SR05" if field in ("obs_dim", "action_dim") else "SR01"
                issues.append((code, field, f"expected a {expected}"))
                break
            valid.append(n)
        if len(set(valid)) > 1:
            issues.append(("SR05" if field.endswith("_dim") else "SR01", field, "conflicting declarations"))
        if not valid:
            return None
        return int(valid[0]) if integer else valid[0]

    physics_dt = number("physics_dt", {"physics_dt", "sim_dt", "simulation_dt", "timestep"}, fallback={"dt"})
    decimation = number("decimation", {"decimation", "control_decimation"}, integer=True)
    control_hz = number("control_hz", {"control_hz", "policy_hz"}, fallback={"hz", "freq_hz"})
    if control_hz is None and physics_dt is not None and not issues:
        control_hz = _rate_from_dt(physics_dt, decimation)

    joints: list[str] = []
    for cand in _deep_find_values(parsed_obj, {"joint_names", "actuated_joints", "dof_names", "joints"}):
        if not isinstance(cand, list) or not cand or not all(isinstance(x, str) and x.strip() for x in cand):
            issues.append(("SR02", "joint_names", "expected a non-empty list of joint names"))
            continue
        names = [x.strip() for x in cand]
        if joints and names != joints:
            issues.append(("SR02", "joint_names", "conflicting declarations"))
            break
        joints = names

    obs_dim = number("obs_dim", {"obs_dim", "num_obs", "num_observations"}, integer=True)
    action_dim = number("action_dim", {"action_dim", "num_actions"}, integer=True)
    if joints and action_dim is not None and len(joints) != action_dim:
        issues.append(
            ("SR05", "action_dim", f"declared action_dim ({action_dim}) conflicts with joint_names length ({len(joints)})")
        )
    if action_dim is None and joints:
        action_dim = len(joints)

    kp_parts = _deep_find_values(parsed_obj, {"stiffness", "kp", "kps", "p_gain", "p_gains"})
    kd_parts = _deep_find_values(parsed_obj, {"damping", "kd", "kds", "d_gain", "d_gains"})

    # When joint_names is absent, enforce named gain key-set parity & canonical order (R3-NEW-3).
    canonical_keys: list[str] | None = None
    if not joints and len(kp_parts) == 1 and len(kd_parts) == 1:
        kp_raw, kd_raw = kp_parts[0], kd_parts[0]
        if isinstance(kp_raw, dict) and isinstance(kd_raw, dict):
            if set(kp_raw) != set(kd_raw):
                issues.append(("SR03", "kp/kd", "named kp and kd gain keys must match"))
            else:
                canonical_keys = sorted(str(k) for k in kp_raw)
        elif isinstance(kp_raw, dict) and isinstance(kd_raw, list) and len(kd_raw) > 1:
            issues.append(("SR03", "kp/kd", "cannot align named gain map with positional gain list without joint_names"))
        elif isinstance(kd_raw, dict) and isinstance(kp_raw, list) and len(kp_raw) > 1:
            issues.append(("SR03", "kp/kd", "cannot align named gain map with positional gain list without joint_names"))

    def gain(field: str, parts: list[Any]) -> list[float]:
        if len(parts) > 1:
            issues.append(("SR03", field, "conflicting or duplicate gain declarations"))
            return []
        result: list[float] = []
        expected_len = len(joints) if joints else action_dim
        for part in parts:
            if isinstance(part, dict):
                if joints and set(part) != set(joints):
                    issues.append(("SR03", field, "named gains must match the joint names"))
                elif not joints and expected_len is not None and len(part) != expected_len:
                    issues.append(("SR03", field, f"expected {expected_len} named gain entries, found {len(part)}"))
                if joints and set(part) == set(joints):
                    values = [part[key] for key in joints]
                elif canonical_keys is not None and set(part) == set(canonical_keys):
                    values = [part[key] for key in canonical_keys]
                else:
                    values = list(part.values())
            elif isinstance(part, list):
                values = part
                if expected_len is not None and len(values) != expected_len:
                    issues.append(("SR03", field, f"expected {expected_len} values, found {len(values)}"))
            else:
                values = [part]
            if not values or any(_as_float(x) is None for x in values):
                issues.append(("SR03", field, "expected finite numeric gains"))
            else:
                result.extend(float(x) for x in values)
        return result

    kp = gain("kp", kp_parts)
    kd = gain("kd", kd_parts)
    scale_cands = _extract_numeric_list_or_map(_deep_find_values(parsed_obj, {"action_scale", "scale"}))
    action_scale = max((abs(x) for x in scale_cands), default=None)

    angle_unit: str | None = None
    declared_units = _deep_find_values(parsed_obj, {"angle_unit", "joint_unit", "action_unit", "action_units"})
    for value in declared_units or _deep_find_values(parsed_obj, {"unit"}):
        unit = str(value).strip().lower()
        if unit in ("rad", "radian", "radians"):
            normalized = "rad"
        elif unit in ("deg", "degree", "degrees"):
            normalized = "deg"
        else:
            if declared_units:
                issues.append(("SR04", "angle_unit", "expected radians or degrees"))
            continue
        if angle_unit and normalized != angle_unit:
            issues.append(("SR04", "angle_unit", "conflicting declarations"))
            break
        angle_unit = normalized

    for da in _deep_find_values(parsed_obj, {"default_angles"}):
        if not isinstance(da, list) or not da or any(_as_float(x) is None for x in da):
            issues.append(("SR03", "default_angles", "expected a non-empty list of finite numbers"))
        elif action_dim is not None and len(da) != action_dim:
            issues.append(("SR03", "default_angles", f"expected {action_dim} values, found {len(da)}"))
        elif joints and len(da) != len(joints):
            issues.append(("SR03", "default_angles", f"expected {len(joints)} values, found {len(da)}"))

    joint_limits: list[dict[str, Any]] = []
    for cand in _deep_find_values(parsed_obj, {"joint_limits", "limits"}):
        if isinstance(cand, list) and cand:
            if all(isinstance(x, list) and len(x) == 2 for x in cand):
                for idx, pair in enumerate(cand):
                    lo = _as_float(pair[0])
                    hi = _as_float(pair[1])
                    jname = joints[idx] if idx < len(joints) else f"joint_{idx}"
                    if lo is None or hi is None:
                        issues.append(("SR03", f"joint_limits.{jname}", "expected two finite bounds"))
                    joint_limits.append(
                        {"name": jname, "lower": lo, "upper": hi, "velocity": None, "effort": None}
                    )
                break
            issues.append(("SR03", "joint_limits", "expected lower and upper pairs"))
        elif isinstance(cand, dict) and cand:
            tmp_limits: list[dict[str, Any]] = []
            for jname, spec in cand.items():
                lo: float | None = None
                hi: float | None = None
                vel: float | None = None
                eff: float | None = None
                if isinstance(spec, list) and len(spec) == 2:
                    lo = _as_float(spec[0])
                    hi = _as_float(spec[1])
                    if lo is None or hi is None:
                        issues.append(("SR03", f"joint_limits.{jname}", "expected two finite bounds"))
                elif isinstance(spec, dict):
                    if not any(k in spec for k in ("lower", "upper", "velocity", "effort")) or any(
                        k in spec and _as_float(spec[k]) is None for k in ("lower", "upper", "velocity", "effort")
                    ):
                        issues.append(("SR03", f"joint_limits.{jname}", "expected finite limits"))
                    lo = _as_float(spec.get("lower"))
                    hi = _as_float(spec.get("upper"))
                    vel = _as_float(spec.get("velocity"))
                    eff = _as_float(spec.get("effort"))
                else:
                    issues.append(("SR03", f"joint_limits.{jname}", "expected a limit record"))
                    continue
                tmp_limits.append(
                    {"name": str(jname), "lower": lo, "upper": hi, "velocity": vel, "effort": eff}
                )
            if tmp_limits:
                if joints:
                    by_name = {item["name"]: item for item in tmp_limits}
                    joint_limits = [by_name[j] for j in joints if j in by_name] + [
                        item for item in tmp_limits if item["name"] not in set(joints)
                    ]
                else:
                    joint_limits = tmp_limits
                break

    invalid_joint_limits: list[dict[str, Any]] = []
    for jl_item in joint_limits:
        err_msg = _validate_joint_limit_entry(jl_item)
        if err_msg is not None:
            invalid_joint_limits.append({"name": jl_item.get("name", "?"), "reason": err_msg})

    return {
        "file_name": file_name,
        "format": fmt,
        "physics_dt": physics_dt,
        "decimation": decimation,
        "control_hz": control_hz,
        "joints": joints,
        "joint_limits": joint_limits,
        "invalid_joint_limits": invalid_joint_limits,
        "non_finite_gains": 0,
        "issues": issues,
        "kp": kp,
        "kd": kd,
        "action_scale": action_scale,
        "angle_unit": angle_unit,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "max_limit": None,
    }


def _rate_from_dt(dt: float, decimation: float | None) -> float | None:
    period = dt * (decimation if decimation is not None else 1.0)
    if period <= 0 or not math.isfinite(period):
        return None
    return _as_float(1.0 / period)


def _drift(left: float, right: float) -> bool:
    return min(left, right) < 0.95 * max(left, right)


def check_sim_to_real_configs(
    sim_cfg: dict[str, Any],
    *,
    target_cfg: dict[str, Any] | None = None,
    onnx_bytes: bytes | None = None,
    onnx_name: str = "",
    onnx_report: OnnxInspectReport | None = None,
    deploy_hz: float | None = None,
) -> dict[str, Any]:
    """Screen physical-model settings, deployment rates and optional policy evidence."""
    findings: list[dict[str, Any]] = []

    def add_finding(code: str, severity: str, title: str, detail: str) -> None:
        findings.append({"code": code, "severity": severity, "title": title, "detail": detail})

    def validated_rate(label: str, cfg: dict[str, Any]) -> float | None:
        issues = cfg.get("issues") or []
        for code, field, reason in issues:
            add_finding(code, "ERROR", "Invalid Configuration Field", f"{label}.{field}: {reason}.")
        if not issues and not (
            any(cfg.get(key) is not None for key in ("physics_dt", "control_hz", "obs_dim", "action_dim"))
            or any(cfg.get(key) for key in ("joints", "kp", "kd", "joint_limits"))
        ):
            add_finding("SR00", "ERROR", "No Usable Configuration",
                        f"{label} has no timing, joint, gain, limit or dimension contract.")
        dt = _as_float(cfg.get("physics_dt"))
        hz = _as_float(cfg.get("control_hz"))
        dec = _as_float(cfg.get("decimation"))
        if cfg.get("decimation") is not None and (dec is None or dec <= 0 or not dec.is_integer()):
            add_finding("SR01", "ERROR", "Invalid Decimation", f"{label}.decimation must be a positive integer.")
            return None
        if cfg.get("control_hz") is not None and (hz is None or hz <= 0):
            add_finding("SR01", "ERROR", "Invalid Control Rate", f"{label}.control_hz must be positive and finite.")
            return None
        if cfg.get("physics_dt") is not None:
            if dt is None or not 0 < dt <= 0.05:
                add_finding("SR01", "ERROR", "Physics Step Outside Screening Range",
                            f"{label}.physics_dt must be in (0, 0.05] seconds.")
                return None
            computed = _rate_from_dt(dt, dec)
            if computed is None:
                add_finding("SR01", "ERROR", "Invalid Derived Rate",
                            f"{label}.physics_dt and decimation produce an unrepresentable control rate.")
                return None
            if hz is not None and (dec is not None or hz > computed) and _drift(hz, computed):
                add_finding("SR01", "ERROR", "Inconsistent Control Rate",
                            f"{label}.control_hz={hz:g} conflicts with physics_dt and decimation ({computed:g} Hz).")
            if hz is None and not any(code == "SR01" for code, _, _ in issues):
                hz = computed
        return hz

    sim_hz = validated_rate("sim", sim_cfg)
    cfg_hz = validated_rate("target", target_cfg) if target_cfg is not None else None
    target_hz = cfg_hz
    if deploy_hz is not None:
        requested = _as_float(deploy_hz)
        if requested is None or requested <= 0:
            add_finding("SR01", "ERROR", "Invalid Deployment Rate", "deploy_hz must be positive and finite.")
        else:
            if cfg_hz is not None and _drift(cfg_hz, requested):
                add_finding("SR01", "ERROR", "Conflicting Deployment Rate",
                            f"deploy_hz={requested:g} conflicts with target.control_hz={cfg_hz:g}.")
            target_hz = requested
            if sim_hz is None and not any(f["code"] == "SR01" for f in findings):
                add_finding("SR01", "ERROR", "No Simulation Rate",
                            "Specify sim.control_hz or physics_dt to compare deployment rates.")
    if sim_hz is not None and target_hz is not None and _drift(sim_hz, target_hz):
        add_finding("SR01", "ERROR", "Control Frequency / physics_dt Drift",
                    f"Sim effective control rate {sim_hz:g} Hz differs from target {target_hz:g} Hz by over 5%.")

    # SR02: Joint order / naming parity (BFS vs DFS joint permutation trap)
    sim_joints: list[str] = list(sim_cfg.get("joints") or [])
    target_joints: list[str] = list(target_cfg.get("joints") or []) if target_cfg else []
    if target_cfg is not None and not findings and not (
        (sim_hz is not None and target_hz is not None)
        or any(sim_cfg.get(k) and target_cfg.get(k) for k in ("joints", "obs_dim", "action_dim", "angle_unit"))
    ):
        add_finding("SR00", "ERROR", "No Shared Deployment Contract",
                    "Declare a common rate, joint list, angle unit or policy dimension to compare the two inputs.")
    for label, names in (("sim", sim_joints), ("target", target_joints)):
        seen: set[str] = set()
        for idx, name in enumerate(names):
            if not name or name in seen:
                add_finding("SR02", "ERROR", "Invalid Joint Identity",
                            f"{label}.joint_names[{idx}] is blank or repeats {name!r}.")
                break
            seen.add(name)
    if sim_joints and target_joints:
        if sim_joints != target_joints:
            sim_names, target_names = set(sim_joints), set(target_joints)
            missing_in_target = [j for j in sim_joints if j not in target_names]
            extra_in_target = [j for j in target_joints if j not in sim_names]
            if missing_in_target or extra_in_target or len(sim_joints) != len(target_joints):
                add_finding(
                    "SR02",
                    "ERROR",
                    "Actuated Joint Set Mismatch",
                    f"Sim ({len(sim_joints)} joints) != Target ({len(target_joints)} joints); missing={missing_in_target[:5]}, extra={extra_in_target[:5]}.",
                )
            else:
                first_idx = next(i for i, (a, b) in enumerate(zip(sim_joints, target_joints)) if a != b)
                add_finding(
                    "SR02",
                    "ERROR",
                    "Joint Order Permutation Mismatch",
                    f"Same {len(sim_joints)} joint names in different order starting at index {first_idx} (sim='{sim_joints[first_idx]}' vs target='{target_joints[first_idx]}').",
                )

    # SR03: Stiffness (kp) & Damping (kd) sanity + non-finite gains + invalid joint limits
    for label, cfg in (("sim", sim_cfg), ("target", target_cfg)):
        if cfg is None:
            continue
        nf_count = int(cfg.get("non_finite_gains") or 0)
        if nf_count > 0:
            add_finding(
                "SR03",
                "ERROR",
                "Non-Finite Actuator Gain",
                f"{nf_count} non-finite (NaN/Inf) gain value(s) detected in {label} config.",
            )
        inv_lims = list(cfg.get("invalid_joint_limits") or [])
        if inv_lims:
            sample = inv_lims[0]
            add_finding(
                "SR03",
                "ERROR",
                "Invalid Joint Limit Bounds",
                f"{label} config has {len(inv_lims)} invalid joint limit(s) (e.g. '{sample['name']}': {sample['reason']}).",
            )
        kps: list[float] = list(cfg.get("kp") or [])
        kds: list[float] = list(cfg.get("kd") or [])
        if any(not math.isfinite(k) or k < 0.0 for k in kps) or any(not math.isfinite(d) or d < 0.0 for d in kds):
            add_finding("SR03", "ERROR", "Negative or Non-Finite Actuator Gain", f"Invalid kp/kd gain detected in {label} config.")
            continue
        act_recs = list(cfg.get("actuators") or [])
        if cfg.get("format") == "MJCF XML" and act_recs:
            # R2-M01 / R3-M01: aggregate damping across ALL actuators targeting the same joint OR tendon.
            agg_kv_by_target: dict[str, float] = {}
            agg_pdamp_by_target: dict[str, float] = {}
            dampratio_targets: set[str] = set()
            for rec in act_recs:
                rkey = f"j:{rec['joint']}" if rec.get("joint") else (f"t:{rec['tendon']}" if rec.get("tendon") else None)
                if rkey:
                    agg_kv_by_target[rkey] = agg_kv_by_target.get(rkey, 0.0) + float(rec.get("kv") or 0.0)
                    if rec.get("passive_damping") is not None:
                        agg_pdamp_by_target[rkey] = max(agg_pdamp_by_target.get(rkey, 0.0), float(rec["passive_damping"]))
                    if rec.get("has_dampratio"):
                        dampratio_targets.add(rkey)
            undamped_names: list[str] = []
            for rec in act_recs:
                rkp = rec.get("kp")
                if rkp is None or rkp <= 0.0:
                    continue
                if rec.get("has_dampratio"):
                    continue
                rjoint = rec.get("joint")
                rtendon = rec.get("tendon")
                rkey = f"j:{rjoint}" if rjoint else (f"t:{rtendon}" if rtendon else None)
                if rkey:
                    if rkey in dampratio_targets:
                        continue
                    eff_damp = agg_kv_by_target.get(rkey, 0.0) + agg_pdamp_by_target.get(rkey, 0.0)
                else:
                    eff_damp = float(rec.get("kv") or 0.0) + float(rec.get("passive_damping") or 0.0)
                if eff_damp <= 0.0:
                    undamped_names.append(str(rjoint or rtendon or rec.get("name")))
            if undamped_names:
                add_finding(
                    "SR03",
                    "ERROR",
                    "Undamped Positive-Stiffness Joint",
                    f"{label} config has kp > 0 with no actuator kv or joint passive damping on {list(dict.fromkeys(undamped_names))[:5]}.",
                )
        elif kps and kds:
            if len(kps) == 1 and cfg.get("format") != "MJCF XML":
                kps *= len(kds)
            if len(kds) == 1 and cfg.get("format") != "MJCF XML":
                kds *= len(kps)
            if cfg.get("format") != "MJCF XML" and len(kps) != len(kds):
                add_finding(
                    "SR03",
                    "ERROR",
                    "Mismatched kp/kd Length",
                    f"{label} config has {len(kps)} kp values vs {len(kds)} kd values.",
                )
            undamped = [i for i in range(min(len(kps), len(kds))) if kps[i] > 0.0 and kds[i] <= 0.0]
            if undamped:
                add_finding(
                    "SR03",
                    "ERROR",
                    "Undamped Positive-Stiffness Joint",
                    f"{label} config has kp > 0 with zero damping kd at joint index(es) {undamped[:5]}.",
                )

    # SR04: Angle unit & rad/deg scale consistency
    sim_unit = sim_cfg.get("angle_unit")
    tgt_unit = target_cfg.get("angle_unit") if target_cfg else None
    if sim_unit and tgt_unit and sim_unit != tgt_unit:
        add_finding(
            "SR04",
            "ERROR",
            "Angle Unit Mismatch (rad vs deg)",
            f"Sim unit '{sim_unit}' conflicts with target hardware unit '{tgt_unit}'.",
        )
    elif target_cfg and target_cfg.get("max_limit") is not None and float(target_cfg["max_limit"]) <= 6.5:
        sc = _as_float(sim_cfg.get("action_scale"))
        if sim_unit == "deg" or (sc is not None and sc > 15.0):
            add_finding(
                "SR04",
                "ERROR",
                "Action Scale / Radian Limit Mismatch",
                f"Target limits appear in radians (max={float(target_cfg['max_limit']):.2f} rad) while sim unit/action_scale suggests degrees (scale={sc}).",
            )

    # SR05: compare explicitly declared dimensions before selecting a policy tensor.
    if target_cfg:
        for key in ("obs_dim", "action_dim"):
            left, right = sim_cfg.get(key), target_cfg.get(key)
            if left is not None and right is not None and left != right:
                add_finding("SR05", "ERROR", "Configured Dimension Mismatch",
                            f"sim.{key}={left} differs from target.{key}={right}.")

    onnx_summary: dict[str, Any] | None = None
    if onnx_bytes is not None:
        if onnx_report is not None:
            raise ValueError("Pass either ONNX bytes or an inspection report.")
        onnx_report = inspect_onnx_bytes(onnx_name or "policy.onnx", onnx_bytes)
    if onnx_report is not None:
        rep = onnx_report

        def select(items: list[Any], aliases: set[str]) -> Any:
            if len(items) == 1:
                return items[0]
            named = [item for item in items if item.name.lower() in aliases]
            return named[0] if len(named) == 1 else None

        obs = select(rep.inputs, {"obs", "observation", "observations", "observation.state", "state"})
        act = select(rep.outputs, {"action", "actions", "policy", "policy_action"})
        onnx_summary = {
            "file_name": rep.file_name,
            "input_name": obs.name if obs else None, "output_name": act.name if act else None,
            "input_shape": obs.shape if obs else [], "output_shape": act.shape if act else [],
            "file_sha256": rep.file_sha256, "weights_sha256": rep.weights_sha256,
            "numeric_coverage": rep.numeric_coverage, "tensor_issue_count": rep.tensor_issue_count,
            "nan_inf_weight_count": rep.nan_inf_weight_count, "tensor_findings": rep.tensor_findings[:5],
        }
        if rep.numeric_coverage != "COMPLETE":
            add_finding("SR05", "ERROR", "Incomplete ONNX Weight Inspection",
                        "Inspect tensor storage and external weight references before deploying.")
        if rep.nan_inf_weight_count:
            add_finding("SR05", "ERROR", "Non-Finite ONNX Weights",
                        f"Decoded {rep.nan_inf_weight_count} NaN or infinite value(s) in policy tensors.")
        for kind, key, tensor in (("Observation", "obs_dim", obs), ("Action", "action_dim", act)):
            expected = sim_cfg.get(key) or (target_cfg or {}).get(key)
            if expected is None and key == "action_dim":
                expected = len(target_joints or sim_joints) or None
            dimension = tensor.shape[-1] if tensor and tensor.shape else None
            if tensor is None or (expected is not None and not isinstance(dimension, int)):
                add_finding("SR05", "ERROR", f"Unresolved ONNX {kind} Shape",
                            f"Select one identifiable {kind.lower()} tensor with a static final dimension to check {key}.")
            elif isinstance(dimension, int) and (dimension <= 0 or (expected is not None and dimension != expected)):
                add_finding("SR05", "ERROR", f"ONNX {kind} Dimension Mismatch",
                            f"Tensor {tensor.name!r} has final dimension {dimension}, expected {key}={expected}.")

    error_count = sum(1 for f in findings if f["severity"] == "ERROR")
    warn_count = sum(1 for f in findings if f["severity"] == "WARN")
    passed = error_count == 0
    incomplete = bool(
        sim_cfg.get("issues") or (target_cfg or {}).get("issues")
        or (onnx_report and onnx_report.numeric_coverage != "COMPLETE")
        or any(f["code"] == "SR00" or f["title"].startswith("Unresolved ONNX") for f in findings)
    )
    finding_codes = sorted(f["code"] for f in findings)

    sim_name = str(sim_cfg.get("file_name") or "sim_config")
    target_name = str(target_cfg.get("file_name")) if target_cfg else "deploy_target"
    digest_payload = {
        "schemaVersion": "wf-simcheck-v1",
        "simName": sim_name,
        "targetName": target_name,
        "passed": passed,
        "errorCount": error_count,
        "warnCount": warn_count,
        "findingCodes": finding_codes,
        "simJointCount": len(sim_joints),
        "targetJointCount": len(target_joints),
        "simControlHz": _json_num(sim_hz or 0.0, 2),
        "targetControlHz": _json_num(target_hz or 0.0, 2),
    }
    canonical = json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sim_check_sha256 = hashlib.sha256(canonical).hexdigest()
    # Retain existing aggregate receipt compatibility. Bind exact source text,
    # requested rate and model weights in a second, independently verifiable hash.
    evidence = {
        "schemaVersion": "wf-sim-evidence-v1",
        "simCheckSha256": sim_check_sha256,
        "simSourceSha256": sim_cfg.get("source_sha256"),
        "targetSourceSha256": (target_cfg or {}).get("source_sha256"),
        "deployHzBinary64": struct.pack(">d", deploy_hz).hex() if deploy_hz is not None else None,
        "modelSha256": (onnx_summary or {}).get("file_sha256"),
        "weightsSha256": (onnx_summary or {}).get("weights_sha256"),
    }
    evidence_sha256 = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "present": True,
        "coverage_status": "INCOMPLETE" if incomplete else "COMPLETE",
        "sim_file": sim_name,
        "target_file": target_name if target_cfg else None,
        "sim_control_hz": _round_hu(sim_hz or 0.0, 2) if sim_hz is not None else None,
        "target_control_hz": _round_hu(target_hz or 0.0, 2) if target_hz is not None else None,
        "sim_joint_count": len(sim_joints),
        "target_joint_count": len(target_joints),
        "sim_joints": sim_joints,
        "target_joints": target_joints,
        "onnx": onnx_summary,
        "error_count": error_count,
        "warn_count": warn_count,
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "findings": findings,
        "sim_check_sha256": sim_check_sha256,
        "evidence": evidence,
        "evidence_sha256": evidence_sha256,
    }
