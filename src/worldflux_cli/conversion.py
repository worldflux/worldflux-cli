"""Evidence for identity-preserving conversions of recorded robot trajectories."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field as factory
from decimal import Decimal, localcontext
import json
import stat
from pathlib import Path
from typing import Any

from . import __version__
from .conversion_video import Picture, VideoBudget, check_cameras, decode_clip
from .delivery import (
    MAX_LINE,
    MAX_ROWS,
    RECEIPT,
    _digest,
    _doc,
    _identifier,
    _inventory,
    _name,
    _rows,
    _sha,
    _snapshot,
    _validate_inventory,
)
from .input_contract import MAX_CONTRACT_BYTES, MAX_INPUT_BYTES, _records
from .mcap_parser import (
    DecodeLimitError,
    UnsupportedCompressionError,
    _decode_ros2_cdr,
    _file_identity,
    read_bounded_input_bytes,
    read_bounded_file_nofollow,
    visit_mcap_messages,
)

SCHEMA = "wf-conversion-v1"
REPORT = "wf-conversion-receipt-v1"
MAX_EXAMPLES = 50
MAX_VALUES = 4_000_000
MAX_DIM = 1024
MAX_CAMERAS = 16
FIELDS = ("action", "observation.state")
Key = tuple[int, int]
Record = dict[str, Any]


class _InvalidData(ValueError):
    """A fixed code safe for a local diagnostic, without untrusted decoder messages."""


def _index(n: Any, maximum: int = 2**63 - 1) -> bool:
    return type(n) is int and 0 <= n <= maximum


def _number(n: Any) -> Decimal:
    if type(n) not in (int, float, Decimal):
        raise _InvalidData("NON_NUMERIC")
    d = Decimal(str(n))
    if not d.is_finite() or not -36 <= d.as_tuple().exponent <= 30 or d.adjusted() > 29:
        raise _InvalidData("INVALID_NUMBER")
    return d


def _label(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 256
        and value.isprintable()
        and value == value.strip()
    )


def _rules(path: Path) -> tuple[Record, str]:
    if not path.is_file():
        raise ValueError("Expected a regular conversion contract.")
    raw = read_bounded_input_bytes(path, max_bytes=MAX_CONTRACT_BYTES)
    doc = json.loads(raw.decode(), object_pairs_hook=_records, parse_float=Decimal)
    required = {
        "schemaVersion",
        "delivery_id",
        "clock",
        "time_atol_ns",
        "action_atol",
        "state_atol",
    }
    if (
        not isinstance(doc, dict)
        or doc.get("schemaVersion") != SCHEMA
        or not required <= doc.keys() <= (required | {"mcap_source", "cameras"})
    ):
        raise ValueError(f"Invalid {SCHEMA} contract keys.")
    _identifier(doc["delivery_id"])
    if doc["clock"] not in ("absolute", "episode_relative") or not _index(doc["time_atol_ns"]):
        raise ValueError(
            "Specify absolute or episode_relative clock and a nonnegative integer time_atol_ns."
        )
    for k in ("action_atol", "state_atol"):
        if _number(doc[k]) < 0:
            raise ValueError(f"{k} must be nonnegative.")
    if "mcap_source" in doc:
        spec = doc["mcap_source"]
        if not isinstance(spec, dict) or set(spec) != {
            "action_topic",
            "state_topic",
            "joints",
            "max_skew_ns",
            "episode_index",
        }:
            raise ValueError("Invalid JointState mapping.")
        names = spec["joints"]
        if (
            not _index(spec["max_skew_ns"])
            or not _index(spec["episode_index"])
            or not all(_label(spec[k]) for k in ("action_topic", "state_topic"))
            or spec["action_topic"] == spec["state_topic"]
            or not isinstance(names, list)
            or not 1 <= len(names) <= MAX_DIM
            or not all(map(_label, names))
            or len(set(names)) != len(names)
        ):
            raise ValueError("Invalid JointState topics, joint order or timing limits.")
    cameras = doc.get("cameras", {})
    if (
        not isinstance(cameras, dict)
        or len(cameras) > MAX_CAMERAS
        or ("mcap_source" in doc and cameras)
    ):
        raise ValueError("Cameras require two trajectory directories and at most 16 camera names.")
    for name, mapping in cameras.items():
        if (
            not _label(name)
            or not isinstance(mapping, dict)
            or set(mapping) != {"source", "target"}
        ):
            raise ValueError("Each camera needs source and target clip lists.")
        for clips in mapping.values():
            if (
                not isinstance(clips, list)
                or not clips
                or not all(
                    isinstance(x, str)
                    and _name(x)
                    and x.startswith("videos/")
                    and x.endswith(".mp4")
                    for x in clips
                )
            ):
                raise ValueError(
                    "List the ordered, root-relative videos/*.mp4 clips for each camera."
                )
    for side in ("source", "target"):
        clips = [_name(path) for camera in cameras.values() for path in camera[side]]
        if len(clips) != len(set(clips)):
            raise ValueError("A clip may appear only once per side.")
    return doc, _sha(raw)


@dataclass
class Evidence:
    counts: Counter[str] = factory(default_factory=Counter)
    examples: list[Record] = factory(default_factory=list)
    incomplete: bool = False
    cursor: Record = factory(default_factory=dict)

    def add(self, code: str, *, unknown: bool = False, **details: Any):
        self.counts[code] += 1
        self.incomplete |= unknown
        if len(self.examples) < MAX_EXAMPLES:
            self.examples.append({"code": code, **details})


@dataclass
class Frame:
    ns: Decimal
    action: tuple[Decimal, ...]
    state: tuple[Decimal, ...]
    task: int | None
    file: str
    row: int


@dataclass
class Dataset:
    side: str
    inventory: dict[str, Record] = factory(default_factory=dict)
    frames: dict[Key, Frame] = factory(default_factory=dict)
    clips: dict[str, list[Picture]] = factory(default_factory=dict)
    values: int = 0
    dimensions: tuple[int, int] | None = None

    def put(self, frame: Record, filename: str, pos: int, ev: Evidence):
        ep, idx = frame.get("episode_index"), frame.get("frame_index")
        if not (_index(ep) and _index(idx)):
            raise _InvalidData("INVALID_KEY")
        location = {"side": self.side, "file": filename, "row": pos, "episode": ep, "frame": idx}
        if (ep, idx) in self.frames:
            ev.add("DUPLICATE_KEY", **location)
            return
        if ("timestamp" in frame) == ("timestamp_ns" in frame):
            raise _InvalidData("AMBIGUOUS_CLOCK")
        if "timestamp_ns" in frame:
            if not _index(frame["timestamp_ns"], 2**64 - 1):
                raise _InvalidData("INVALID_TIMESTAMP_NS")
            ns = Decimal(frame["timestamp_ns"])
        else:
            ns = _number(frame["timestamp"]) * 1_000_000_000
        if "task_index" in frame and not _index(frame["task_index"]):
            raise _InvalidData("INVALID_TASK")
        action, state = (frame.get(k) for k in FIELDS)
        if not all(isinstance(v, list) and 1 <= len(v) <= MAX_DIM for v in (action, state)):
            raise _InvalidData("INVALID_VECTOR")
        dims = len(action), len(state)
        self.values += sum(dims)
        if self.values > MAX_VALUES:
            raise DecodeLimitError("Vector budget exceeded.")
        if self.dimensions is None:
            self.dimensions = dims
        if self.dimensions != dims:
            ev.add("INCONSISTENT_WIDTH", **location)
        self.frames[ep, idx] = Frame(
            ns,
            tuple(map(_number, action)),
            tuple(map(_number, state)),
            frame.get("task_index"),
            filename,
            pos,
        )


def _joints(raw: bytes, spec: Record, dataset: Dataset, filename: str, ev: Evidence):
    """One episode. Two explicitly named JointState position streams, no interpolation."""
    state, action = spec["state_topic"], spec["action_topic"]
    streams: dict[str, list[tuple[int, list]]] = {state: [], action: []}

    ids: dict[str, int] = {}
    duplicates: set[str] = set()

    def collect(channel, topic, schema, encoding, stamp, payload):
        if topic not in streams:
            return
        if ids.setdefault(topic, channel) != channel:
            if topic not in duplicates:
                duplicates.add(topic)
                ev.add("MULTIPLE_CHANNELS", unknown=True, topic=topic, side="source")
            return
        if (
            schema not in ("sensor_msgs/msg/JointState", "sensor_msgs/JointState")
            or encoding != "cdr"
        ):
            raise _InvalidData("UNSUPPORTED_SCHEMA")
        rows = streams[topic]
        if (
            len(rows) >= MAX_ROWS
            or len(payload) > MAX_LINE
            or (len(rows) + 1) * len(spec["joints"]) * 2 > MAX_VALUES
        ):
            raise DecodeLimitError("JointState budget exceeded.")
        msg = _decode_ros2_cdr(schema, payload, stamp, topic)
        if not msg:
            raise _InvalidData("BAD_CDR")
        if msg.get("joint_names") != spec["joints"]:
            ev.add(
                "JOINT_ORDER",
                unknown=True,
                side="source",
                file=filename,
                topic=topic,
                row=len(rows),
            )
            return
        values = msg.get("observation.state", [])
        if len(values) != len(spec["joints"]) or (rows and stamp <= rows[-1][0]):
            raise _InvalidData("POSITIONS_OR_CLOCK")
        rows.append((stamp, values))

    channels = visit_mcap_messages(raw, collect)
    for topic in streams:
        n = sum(v[0] == topic for v in channels.values())
        if n == 0:
            ev.add("MCAP_CHANNEL_UNAVAILABLE", side="source", topic=topic, unknown=True)
        elif n > 1 and topic not in duplicates:
            ev.add("MULTIPLE_CHANNELS", side="source", topic=topic, unknown=True)
    if ev.incomplete:
        return
    a, b = streams[state], streams[action]
    if not a or not b:
        ev.add("NO_JOINT_SAMPLES", unknown=True, side="source")
        return
    if len(a) != len(b):
        ev.add("UNPAIRED_MESSAGES", unknown=True, state_count=len(a), action_count=len(b))
        return
    for idx, ((t, obs), (u, cmd)) in enumerate(zip(a, b, strict=True)):
        if abs(t - u) > spec["max_skew_ns"]:
            ev.add(
                "PAIR_SKEW",
                unknown=True,
                frame=idx,
                skew_ns=abs(t - u),
                limit_ns=spec["max_skew_ns"],
            )
    if ev.counts["PAIR_SKEW"]:
        return
    for idx, ((t, obs), (_, cmd)) in enumerate(zip(a, b, strict=True)):
        dataset.put(
            {
                "episode_index": spec["episode_index"],
                "frame_index": idx,
                "action": cmd,
                "observation.state": obs,
                "timestamp_ns": t,
            },
            filename,
            idx,
            ev,
        )


def _input_stat(path: Path, context: str = "conversion input"):
    full = path.absolute()
    try:
        for parent in (*reversed(full.parents), full):
            st = parent.lstat()
            if (
                stat.S_ISLNK(st.st_mode)
                or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ValueError(f"Linked {context}.")
    except OSError as exc:
        raise ValueError(f"Cannot inspect {context}.") from exc
    return st


def _directory(path: Path, context: str = "conversion input") -> bool:
    return _is_directory(_input_stat(path, context))


def _is_directory(st) -> bool:
    if stat.S_ISDIR(st.st_mode):
        return True
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("Expected a regular unlinked file.")
    return False


def _files(path: Path):
    before = _input_stat(path)
    if _is_directory(before):
        yield from _snapshot(path, _inventory(path))
    else:
        _name(path.name)
        raw, _ = read_bounded_file_nofollow(
            path.parent, path.name, max_bytes=MAX_INPUT_BYTES,
            allowed_root=path.parent, expected_identity=_file_identity(before),
        )
        yield path.name, {"bytes": len(raw), "sha256": _sha(raw)}, raw
    after = _input_stat(path)
    if (before.st_dev, before.st_ino, before.st_ctime_ns, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_ctime_ns,
        after.st_mtime_ns,
    ):
        raise ValueError("Conversion input changed during inspection.")


def _load(side: str, path: Path, doc: Record, ev: Evidence) -> Dataset:
    dataset = Dataset(side)
    spec = doc.get("mcap_source") if side == "source" else None
    declared = {f for cam in doc.get("cameras", {}).values() for f in cam[side]}
    budget = VideoBudget()
    row_count = 0
    for name, info, raw in _files(path):
        ev.cursor = {"file": name}
        dataset.inventory[name] = info
        if spec:
            _joints(raw, spec, dataset, name, ev)
        elif name in declared:
            dataset.clips[name] = decode_clip(raw, budget)
        elif name.startswith("videos/") or name.lower().endswith((".mp4", ".mov", ".mkv", ".avi")):
            ev.add("UNMAPPED_VIDEO", unknown=True, side=side, file=name)
        elif name.startswith("meta/"):
            pass
        elif name.lower().endswith((".jsonl", ".parquet")):
            start = row_count
            ev.cursor["row"] = 0
            for pos, row in enumerate(_rows(raw, name.lower(), MAX_ROWS - start, exact=True)):
                if not isinstance(row, dict):
                    raise _InvalidData("INVALID_ROW")
                dataset.put(row, name, pos, ev)
                row_count += 1
                ev.cursor["row"] = pos + 1
            if start == row_count:
                ev.add("EMPTY_SHARD", unknown=True, side=side, file=name)
        else:
            ev.add("UNSUPPORTED_FILE", unknown=True, side=side, file=name)
        ev.cursor.clear()
    for name in sorted(declared - dataset.clips.keys()):
        ev.add("MISSING_CLIP", unknown=True, side=side, file=name)
    if not dataset.frames and not (spec and ev.counts):
        ev.add("EMPTY_TRAJECTORY", unknown=True, side=side)
    return dataset


def _sequence(dataset: Dataset, ev: Evidence) -> dict[int, Decimal]:
    origins = {}
    prev: dict[int, tuple[int, Decimal]] = {}
    for (ep, idx), row in sorted(dataset.frames.items()):
        loc = {"side": dataset.side, "episode": ep, "frame": idx, "file": row.file, "row": row.row}
        origins.setdefault(ep, row.ns)
        if idx != (prev[ep][0] + 1 if ep in prev else 0):
            ev.add("FRAME_GAP", **loc)
        if ep in prev and row.ns <= prev[ep][1]:
            ev.add("CLOCK_ORDER", **loc)
        prev[ep] = idx, row.ns
    return origins


def _compare(a: Dataset, b: Dataset, doc: Record, ev: Evidence) -> Record:
    orig_a, orig_b = _sequence(a, ev), _sequence(b, ev)
    max_error = {"time_ns": Decimal(0), "action": Decimal(0), "state": Decimal(0)}
    matches = 0
    measured = set()
    for ep, idx in sorted(a.frames.keys() | b.frames.keys()):
        x, y = a.frames.get((ep, idx)), b.frames.get((ep, idx))
        loc = {"episode": ep, "frame": idx}
        if x is None or y is None:
            existing = x or y
            ev.add(
                "EXTRA_FRAME" if x is None else "MISSING_FRAME",
                **loc,
                file=existing.file,
                row=existing.row,
            )
            continue
        matches += 1
        measured.add("time_ns")
        loc.update(source_file=x.file, source_row=x.row, target_file=y.file, target_row=y.row)
        if x.task != y.task:
            ev.add("TASK_INDEX", **loc)
        t, u = x.ns, y.ns
        if doc["clock"] == "episode_relative":
            t, u = t - orig_a[ep], u - orig_b[ep]
        error = abs(t - u)
        max_error["time_ns"] = max(error, max_error["time_ns"])
        if error > doc["time_atol_ns"]:
            ev.add("TIME_SHIFT", **loc, error_ns=str(error))
        for field in ("action", "state"):
            left, right = getattr(x, field), getattr(y, field)
            if len(left) != len(right):
                ev.add("DIMENSION", **loc, field=field, source_dim=len(left), target_dim=len(right))
                continue
            errors = [abs(i - j) for i, j in zip(left, right, strict=True)]
            measured.add(field)
            peak = max(errors)
            max_error[field] = max(peak, max_error[field])
            if peak > doc[field + "_atol"]:
                ev.add(
                    field.upper() + "_DRIFT",
                    **loc,
                    axis=errors.index(peak),
                    max_abs_error=str(peak),
                )
    return {
        "matched_keys": matches,
        "source_episodes": len(orig_a),
        "target_episodes": len(orig_b),
        "max_abs_error": {k: str(v) if k in measured else None for k, v in max_error.items()},
    }


def _acceptance(path: Path, doc: Record) -> tuple[str, Record]:
    prior, _ = _doc(path, RECEIPT)
    digest = prior.pop("report_sha256", None)
    if (
        digest != _digest(prior)
        or prior.get("verdict") != "ACCEPT"
        or type(prior.get("exit_code")) is not int
        or prior["exit_code"] != 0
        or prior.get("counts") != {}
        or prior.get("findings") != []
        or prior["delivery_id"] != doc["delivery_id"]
        or prior.get("kind") != "trajectory"
        or not isinstance(prior.get("inventory"), dict)
    ):
        raise ValueError(
            "Expected an intact ACCEPT receipt for this exact target lot and delivery ID."
        )
    _validate_inventory(prior["inventory"])
    return digest, prior["inventory"]


def verify_conversion(
    source: Path, target: Path, contract: Path, acceptance: Path | None = None
) -> Record:
    """Compare identities first, then declared signals. Preserve uncertainty in the verdict."""
    doc, digest = _rules(contract)
    for side, path in (("source", source), ("target", target)):
        directory = _directory(path)
        if (not directory and path.suffix.lower() == ".mcap") != (
            side == "source" and "mcap_source" in doc
        ):
            raise ValueError(
                "mcap_source requires exactly one source .mcap file and a numeric target."
            )
        if doc.get("cameras") and not directory:
            raise ValueError("Camera checks need two directories.")
    left, right = source.resolve(), target.resolve()
    if (
        left.is_relative_to(right)
        or right.is_relative_to(left)
        or (left.exists() and right.exists() and left.samefile(right))
    ):
        raise ValueError("Select distinct non-overlapping inputs.")
    prior = _acceptance(acceptance, doc) if acceptance else None
    ev = Evidence()
    datasets = {}
    complete = True
    summary: Record = {"matched_keys": 0, "compared_pictures": 0}
    with localcontext() as ctx:
        ctx.prec = 100
        for side, path in (("source", source), ("target", target)):
            ev.cursor.clear()
            try:
                datasets[side] = _load(side, path, doc, ev)
            except (UnsupportedCompressionError, ImportError):
                ev.add("DECODER_UNAVAILABLE", unknown=True, side=side, **ev.cursor)
                complete = False
            except (DecodeLimitError, RecursionError):
                ev.add("DECODE_LIMIT", unknown=True, side=side, **ev.cursor)
                complete = False
            except OSError:
                ev.add("READ_ERROR", unknown=True, side=side, **ev.cursor)
                complete = False
            except (ValueError, ArithmeticError) as error:
                ev.add(
                    "INVALID_INPUT",
                    unknown=True,
                    side=side,
                    reason=str(error) if isinstance(error, _InvalidData) else "INVALID_FORMAT",
                    **ev.cursor,
                )
                complete = False
        if complete:
            a, b = datasets["source"], datasets["target"]
            if a.frames and b.frames and not ev.incomplete:
                summary.update(_compare(a, b, doc, ev))
                if doc.get("cameras"):
                    if (
                        a.frames.keys() != b.frames.keys()
                        or ev.counts["DUPLICATE_KEY"]
                        or ev.counts["FRAME_GAP"]
                    ):
                        summary["camera_check"] = "SKIPPED_KEY_MISMATCH"
                    else:
                        summary["compared_pictures"] = check_cameras(a, b, doc, ev)
                        summary["camera_check"] = "CHECKED"
    linked = None
    if prior and "target" in datasets:
        if prior[1] != datasets["target"].inventory:
            raise ValueError("Target inventory differs from the ACCEPT receipt.")
        linked = prior[0]
    result = {
        "schemaVersion": REPORT,
        "tool_version": __version__,
        "delivery_id": doc["delivery_id"],
        "contract_sha256": digest,
        "target_acceptance_sha256": linked,
        "scope": {
            "clock": doc["clock"],
            "time_atol_ns": doc["time_atol_ns"],
            "action_atol": str(doc["action_atol"]),
            "state_atol": str(doc["state_atol"]),
            "cameras": sorted(doc.get("cameras", {})),
            "mcap_source": "mcap_source" in doc,
        },
        "datasets": {
            side: {
                "inventory_sha256": _digest(ds.inventory),
                "file_count": len(ds.inventory),
                "frames": len(ds.frames),
            }
            for side, ds in datasets.items()
        },
        "summary": summary,
        "findings": ev.examples,
        "counts": dict(sorted(ev.counts.items())),
        "finding_count": sum(ev.counts.values()),
        "verdict": "INCOMPLETE" if ev.incomplete else "MISMATCH" if ev.counts else "MATCH",
        "exit_code": 3 if ev.incomplete else 1 if ev.counts else 0,
    }
    result["report_sha256"] = _digest(result)
    return result
