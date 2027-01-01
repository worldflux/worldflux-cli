"""Deterministic LeRobot v2.0/v2.1/v3.0 dataset basics, kinematics, video quality & sync checks (LR01-LR08).

Zero required third-party Python dependencies (pure stdlib). Local video inspection uses
optional ``ffprobe`` / ``ffmpeg`` executables with strict offline protocol whitelisting,
``stdin=DEVNULL``, bounded stderr, and fail-transparent ``SKIPPED_NO_FFMPEG`` reporting.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from typing import Any

from .lerobot_layout import check_episode_layout
from .mcap_parser import read_bounded_input_bytes


_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".webm", ".mov"}
_MAX_SCANNED_VIDEOS = 64
_MAX_VIDEO_SCAN_WALL_S = 60.0
_MAX_JSON_META_BYTES = 32 * 1024 * 1024
_MAX_STDERR_BYTES = 4 * 1024 * 1024
_MAX_PAIR_CHECKS = 50_000
_MAX_EPISODE_RANGE_EXPANSION = 100_000

_BLACK_START_RE = re.compile(
    r"black_start:\s*(\d+(?:\.\d+)?)\s+black_end:\s*(\d+(?:\.\d+)?)\s+black_duration:\s*(\d+(?:\.\d+)?)"
)
_FREEZE_START_RE = re.compile(r"freeze_start:\s*(\d+(?:\.\d+)?)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*(\d+(?:\.\d+)?)")
# v3 file-NNN.mp4 stores several episodes. Only v2 episode names carry IDs.
_EPISODE_NUM_RE = re.compile(r"episode[_-]?(\d+)", re.IGNORECASE)
_GRIPPER_NAME_RE = re.compile(r"(?:gripper|finger|grasp|jaw|clamp)", re.IGNORECASE)


def _is_finite_num(val: Any) -> bool:
    try:
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)
    except OverflowError:
        return False


def _opt_num(*vals: Any) -> float | None:
    for v in vals:
        if _is_finite_num(v):
            return float(v)
        if isinstance(v, str):
            s = v.strip()
            if s:
                try:
                    fv = float(s)
                    if math.isfinite(fv):
                        return fv
                except ValueError:
                    pass
    return None


def _round_hu(value: float, ndigits: int = 4) -> float:
    if not math.isfinite(value):
        return 0.0
    if abs(value) >= 1e20:
        out = round(float(value), max(0, ndigits))
        return 0.0 if out == 0.0 else out
    quant = Decimal("1") if ndigits <= 0 else Decimal("1." + ("0" * ndigits))
    out = float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))
    return 0.0 if out == 0.0 else out


def _detect_timestamp_scale(timestamps: list[float | None], episodes: list[int]) -> float:
    """Return divisor to convert raw timestamps to seconds (1, 1e3, 1e6, or 1e9)."""
    finite = [ts for ts in timestamps if ts is not None and math.isfinite(ts)]
    if not finite:
        return 1.0
    max_abs = max(abs(t) for t in finite)
    if max_abs > 1e16:
        return 1e9
    if max_abs > 1e13:
        return 1e6
    if max_abs > 1e11:
        return 1e3
    pos_dts: list[float] = []
    for i in range(1, len(timestamps)):
        if episodes[i] == episodes[i - 1] and timestamps[i] is not None and timestamps[i - 1] is not None:
            dt = timestamps[i] - timestamps[i - 1]
            if dt > 0:
                pos_dts.append(dt)
    if pos_dts:
        med_dt = statistics.median(pos_dts)
        if med_dt >= 1e6:
            return 1e9
        if med_dt >= 5e3:
            return 1e6
        if med_dt >= 10.0:
            return 1e3
    return 1.0


def _safe_child_path(root: Path, rel_candidates: list[str]) -> Path | None:
    """Return first existing candidate contained strictly within ``root``."""
    try:
        resolved_root = root.resolve()
    except (OSError, ValueError):
        return None
    for rel in rel_candidates:
        cand = root / rel
        if not cand.exists() or not cand.is_file():
            continue
        try:
            resolved = cand.resolve()
            if not resolved.is_relative_to(resolved_root):
                continue
        except (OSError, ValueError):
            continue
        return resolved
    return None


def _load_json_dict(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        raw = read_bounded_input_bytes(path, max_bytes=_MAX_JSON_META_BYTES, nofollow=True)
        loaded = json.loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    return loaded if isinstance(loaded, dict) else None


def parse_episode_spec(
    spec: str | None,
    *,
    max_episode_bound: int | None = None,
    max_expanded: int = _MAX_EPISODE_RANGE_EXPANSION,
) -> set[int]:
    """Parse comma-separated episode indices and bounded ranges (half-open ``a:b`` or closed ``a-b``)."""
    out: set[int] = set()
    if spec is None:
        return out
    text = str(spec).strip()
    if not text:
        return out
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" in part:
            pieces = part.split(":")
            if len(pieces) != 2:
                raise ValueError(f"Invalid episode slice token: {part!r}")
            lo_s, hi_s = pieces[0].strip(), pieces[1].strip()
            lo = int(lo_s) if lo_s else 0
            if hi_s:
                hi = int(hi_s)
            elif max_episode_bound is not None:
                hi = int(max_episode_bound)
            else:
                raise ValueError(f"Open-ended episode slice {part!r} requires a known episode upper bound.")
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid episode slice bounds: {part!r}")
            if (hi - lo) > max_expanded or (len(out) + (hi - lo)) > max_expanded:
                raise ValueError(f"Episode slice {part!r} exceeds maximum expansion limit ({max_expanded}).")
            out.update(range(lo, hi))
        elif "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not pieces[0].strip() or not pieces[1].strip():
                raise ValueError(f"Invalid episode range token: {part!r}")
            lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid episode range bounds: {part!r}")
            span = (hi - lo) + 1
            if span > max_expanded or (len(out) + span) > max_expanded:
                raise ValueError(f"Episode range {part!r} exceeds maximum expansion limit ({max_expanded}).")
            out.update(range(lo, hi + 1))
        else:
            val = int(part)
            if val < 0:
                raise ValueError(f"Negative episode index not allowed: {val}")
            out.add(val)
            if len(out) > max_expanded:
                raise ValueError(f"Episode list exceeds maximum expansion limit ({max_expanded}).")
    return out


def _extract_eval_episodes_from_info(
    info: dict[str, Any] | None,
    *,
    max_episode_bound: int | None = None,
) -> set[int]:
    if not info:
        return set()
    splits = info.get("splits")
    if not isinstance(splits, dict):
        return set()
    total_eps = _opt_num(info.get("total_episodes"))
    bound = int(total_eps) if total_eps is not None and total_eps > 0 else max_episode_bound
    eval_eps: set[int] = set()
    for key, val in splits.items():
        klow = str(key).lower()
        if not any(tok in klow for tok in ("val", "test", "eval")):
            continue
        if isinstance(val, str):
            try:
                eval_eps.update(parse_episode_spec(val, max_episode_bound=bound))
            except ValueError:
                continue
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                    eval_eps.add(item)
    return eval_eps


def _extract_feature_names(info: dict[str, Any] | None, feature_key: str) -> list[str]:
    if not info:
        return []
    feats = info.get("features")
    if not isinstance(feats, dict):
        return []
    fdef = feats.get(feature_key)
    if not isinstance(fdef, dict):
        return []
    names = fdef.get("names")
    if isinstance(names, list) and all(isinstance(x, str) for x in names):
        return [x.strip() for x in names]
    if isinstance(names, dict):
        motors = names.get("motors")
        if isinstance(motors, list) and all(isinstance(x, str) for x in motors):
            return [x.strip() for x in motors]
    return []


def _extract_vector(raw: Any) -> tuple[list[float], list[bool]] | None:
    if not isinstance(raw, list) or not raw:
        return None
    if not any(_is_finite_num(x) or (isinstance(x, (int, float)) and not isinstance(x, bool)) for x in raw):
        return None
    vec: list[float] = []
    valid: list[bool] = []
    for x in raw:
        if _is_finite_num(x):
            vec.append(float(x))
            valid.append(True)
        else:
            vec.append(0.0)
            valid.append(False)
    return vec, valid


def _detect_gripper_dims(
    action_records: list[dict[str, Any]],
    base_dim: int,
    explicit_dims: list[int] | None = None,
    feature_names: list[str] | None = None,
) -> list[int]:
    if explicit_dims is not None:
        return sorted({int(d) for d in explicit_dims if 0 <= int(d) < base_dim})
    # Priority 1: info.json features.action.names
    if feature_names:
        named = [i for i, n in enumerate(feature_names) if i < base_dim and _GRIPPER_NAME_RE.search(n)]
        if named:
            return named
    if base_dim < 6 or len(action_records) < 4:
        return []
    discrete: list[int] = []
    for d in range(base_dim):
        vals = [r["action"][d] for r in action_records if r["valid_a"][d]]
        if not vals:
            continue
        uniq = {round(v, 3) for v in vals}
        if 2 <= len(uniq) <= 3:
            discrete.append(d)
    if discrete and len(discrete) < base_dim:
        return discrete
    last = base_dim - 1
    vals = [r["action"][last] for r in action_records if r["valid_a"][last]]
    if vals:
        uniq = {round(v, 2) for v in vals}
        lo, hi = min(vals), max(vals)
        if 2 <= len(uniq) <= 4 and ((-0.05 <= lo and hi <= 1.05) or (-1.05 <= lo and hi <= 1.05)):
            return [last]
    return []


def _extract_stat_vector(feature_stats: Any, key: str) -> list[float] | None:
    if not isinstance(feature_stats, dict):
        return None
    raw = feature_stats.get(key)
    # Unwrap LeRobot nested [[...]] or 1-element scalar wrappers
    while isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
        raw = raw[0]
    if isinstance(raw, list) and raw:
        flat: list[float] = []
        for item in raw:
            if isinstance(item, list) and len(item) == 1 and _is_finite_num(item[0]):
                flat.append(float(item[0]))
            elif _is_finite_num(item):
                flat.append(float(item))
            else:
                return None
        return flat
    if _is_finite_num(raw):
        return [float(raw)]
    return None


def _extract_stat_count(feature_stats: Any) -> int | None:
    if not isinstance(feature_stats, dict):
        return None
    raw = feature_stats.get("count")
    while isinstance(raw, list) and raw:
        raw = raw[0]
    if _is_finite_num(raw) and int(float(raw)) >= 0:
        return int(float(raw))
    return None


def _load_aggregated_episodes_stats(path: Path | None) -> dict[str, dict[str, Any]] | None:
    """Load LeRobot v2.1 ``meta/episodes_stats.jsonl`` and aggregate per-feature min/max/mean/std/count."""
    if path is None:
        return None
    try:
        raw = read_bounded_input_bytes(path, max_bytes=_MAX_JSON_META_BYTES, nofollow=True)
        lines = raw.decode("utf-8-sig").splitlines()
    except (OSError, ValueError):
        return None

    acc: dict[str, dict[str, Any]] = {}
    for line in lines:
        trimmed = line.strip()
        if not trimmed:
            continue
        try:
            obj = json.loads(trimmed)
        except (ValueError, RecursionError):
            return None
        if not isinstance(obj, dict):
            continue
        stats_obj = obj.get("stats")
        if not isinstance(stats_obj, dict):
            continue
        for fkey in ("action", "observation.state"):
            fstats = stats_obj.get(fkey)
            if not isinstance(fstats, dict):
                continue
            cnt = _extract_stat_count(fstats) or 0
            if cnt <= 0:
                continue
            smin = _extract_stat_vector(fstats, "min")
            smax = _extract_stat_vector(fstats, "max")
            smean = _extract_stat_vector(fstats, "mean")
            sstd = _extract_stat_vector(fstats, "std")
            ref = smean or smin or smax
            if not ref:
                continue
            dim = len(ref)
            slot = acc.setdefault(
                fkey,
                {
                    "dim": dim,
                    "count": 0,
                    "min": [float("inf")] * dim,
                    "max": [float("-inf")] * dim,
                    "sum": [0.0] * dim,
                    "sum_sq": [0.0] * dim,
                    "has_std": True,
                },
            )
            if slot["dim"] != dim:
                continue
            slot["count"] += cnt
            for d in range(dim):
                if smin is not None and d < len(smin):
                    slot["min"][d] = min(slot["min"][d], smin[d])
                if smax is not None and d < len(smax):
                    slot["max"][d] = max(slot["max"][d], smax[d])
                if smean is not None and d < len(smean):
                    m = smean[d]
                    slot["sum"][d] += m * cnt
                    if sstd is not None and d < len(sstd):
                        sd = sstd[d]
                        slot["sum_sq"][d] += cnt * (sd * sd + m * m)
                    else:
                        slot["has_std"] = False
                else:
                    slot["has_std"] = False

    if not acc:
        return None
    out: dict[str, dict[str, Any]] = {}
    for fkey, slot in acc.items():
        n = slot["count"]
        if n <= 0:
            continue
        dim = slot["dim"]
        entry: dict[str, Any] = {"count": [n]}
        if all(math.isfinite(x) for x in slot["min"]):
            entry["min"] = slot["min"]
        if all(math.isfinite(x) for x in slot["max"]):
            entry["max"] = slot["max"]
        means = [slot["sum"][d] / n for d in range(dim)]
        entry["mean"] = means
        if slot["has_std"]:
            stds: list[float] = []
            for d in range(dim):
                var = max(0.0, (slot["sum_sq"][d] / n) - (means[d] ** 2))
                stds.append(math.sqrt(var))
            entry["std"] = stds
        out[fkey] = entry
    return out or None


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 5:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    # Scale to avoid OverflowError on huge finite values
    max_x = max(abs(xs[i] - mx) for i in range(n))
    max_y = max(abs(ys[i] - my) for i in range(n))
    if max_x < 1e-12 or max_y < 1e-12:
        return None
    num = 0.0
    sx2 = 0.0
    sy2 = 0.0
    for i in range(n):
        dx = (xs[i] - mx) / max_x
        dy = (ys[i] - my) / max_y
        num += dx * dy
        sx2 += dx * dx
        sy2 += dy * dy
    den = math.sqrt(sx2) * math.sqrt(sy2)
    if den < 1e-12:
        return None
    return max(-1.0, min(1.0, num / den))


def _gripper_cycles(
    rows: list[dict[str, Any]], dim: int, lo: float, hi: float, scale: float,
) -> tuple[list[int], list[float], list[int]]:
    """Count rapid traversals between opposite end bands, not changes in slope."""
    toggles: list[int] = []
    times: list[float] = []
    partial: list[int] = []
    turns: list[tuple[int, float]] = []
    direction = 0
    side = 0
    last_switch: int | None = None

    def rapid(first: int, second: int) -> bool:
        a, b = rows[first]["ts"], rows[second]["ts"]
        if a is None or b is None:
            return second - first <= 3
        return 0 < (b - a) / scale <= 0.2 + 1e-10

    def frame(pos: int) -> int:
        return rows[pos]["fi"] if rows[pos]["fi"] is not None else pos

    for i, record in enumerate(rows):
        previous = rows[i - 1] if i else None
        broken = previous is not None and (
            (previous["fi"] is not None and record["fi"] is not None and record["fi"] - previous["fi"] != 1)
            or (previous["ts"] is not None and record["ts"] is not None and record["ts"] <= previous["ts"])
        )
        if broken or not record["valid_a"][dim]:
            direction = side = 0
            turns.clear()
            last_switch = None
            if not record["valid_a"][dim]:
                continue
        level = (record["action"][dim] - lo) / (hi - lo)
        band = -1 if level <= 0.15 else 1 if level >= 0.85 else 0
        if band and band != side:
            if side:
                if last_switch is not None and rapid(last_switch, i):
                    toggles.append(frame(i))
                    if record["ts"] is not None:
                        times.append(record["ts"] / scale)
                last_switch = i
            side = band

        # Partial travel is ambiguous. Preserve evidence for review if a control
        # returns to each of two stable setpoints three times in rapid succession.
        if partial:
            continue
        if not turns:
            turns.append((i, level))
            continue
        delta = level - turns[-1][1]
        if not delta:
            continue
        sign = 1 if delta > 0 else -1
        if direction != sign:
            turns.append((i, level))
            turns = turns[-6:]
        else:
            turns[-1] = (i, level)
        direction = sign
        if len(turns) == 6:
            even = [v for _, v in turns[::2]]
            odd = [v for _, v in turns[1::2]]
            separation = abs(statistics.median(even) - statistics.median(odd))
            if (separation > 0 and max(max(even)-min(even), max(odd)-min(odd)) <= 0.15 * separation
                    and all(rapid(a[0], b[0]) for a,b in zip(turns, turns[1:]))):
                partial = [frame(pos) for pos,_ in turns]
    return toggles, times, partial


def _named_joint_signals(
    episodes: list[list[dict[str, Any]]], action_names: list[str], state_names: list[str],
    dimensions: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare paired position channels only where metadata identifies the same joint."""
    frozen, offsets = [], []
    action_counts = Counter(action_names)
    state_counts = Counter(state_names)
    state_indices = {name: i for i, name in enumerate(state_names)}
    for d in dimensions:
        if d >= len(action_names) or not action_names[d]:
            continue
        joint = action_names[d]
        if state_counts[joint] != 1 or action_counts[joint] != 1:
            continue
        sd = state_indices[joint]
        commands: list[float] = []
        measurements: list[float] = []
        for rows in episodes:
            valid = [r for r in rows if r["valid_a"][d] and sd < len(r["state"]) and r["valid_s"][sd]]
            if len(valid) < 16:
                continue
            a = [r["action"][d] for r in valid]
            s = [r["state"][sd] for r in valid]
            commands.extend(a)
            measurements.extend(s)
            a_range, s_range = max(a) - min(a), max(s) - min(s)
            if min(a_range, s_range) <= 1e-8 and max(a_range, s_range) >= 1e-3:
                frozen.append({
                    "episode_index": valid[0]["ep"], "frame_index": valid[0]["fi"],
                    "row_index": valid[0]["row_idx"], "last_frame_index": valid[-1]["fi"],
                    "field": "action" if a_range <= 1e-8 else "observation.state", "joint": joint,
                    "dim": d if a_range <= 1e-8 else sd, "samples": len(valid),
                    "other_range": _round_hu(max(a_range, s_range), 5),
                })
        if len(commands) < 32:
            continue
        span = max(measurements) - min(measurements)
        if span <= 1e-3 or (_pearson_corr(commands, measurements) or 0.0) < 0.90:
            continue
        residuals = [a - s for a, s in zip(commands, measurements)]
        gap = statistics.median(residuals)
        mad = statistics.median(abs(value - gap) for value in residuals)
        if abs(gap) > max(0.10 * span, 5 * mad):
            offsets.append({
                "joint": joint, "action_dim": d, "state_dim": sd, "samples": len(commands),
                "median_command_minus_state": _round_hu(gap, 5),
                "median_absolute_deviation": _round_hu(mad, 5),
                "offset_pct_of_state_range": _round_hu(100 * abs(gap) / span, 2),
            })
    return frozen, offsets


def _resample_trajectory(traj: list[list[float]], num_points: int = 16) -> list[list[float]]:
    if not traj:
        return []
    if len(traj) == 1:
        return [list(traj[0]) for _ in range(num_points)]
    n = len(traj)
    dim = len(traj[0])
    out: list[list[float]] = []
    for k in range(num_points):
        pos = (k / max(1, num_points - 1)) * (n - 1)
        i0 = int(math.floor(pos))
        i1 = min(n - 1, i0 + 1)
        alpha = pos - i0
        out.append([traj[i0][d] * (1.0 - alpha) + traj[i1][d] * alpha for d in range(dim)])
    return out


def _collect_video_files(
    dataset_dir: Path,
    max_videos: int = _MAX_SCANNED_VIDEOS,
    *,
    follow_symlinks: bool = False,
) -> tuple[list[Path], int, bool]:
    """Collect video files with camera-balanced round-robin selection when capped."""
    try:
        resolved_root = dataset_dir.resolve()
    except (OSError, ValueError):
        return [], 0, False
    matched: list[Path] = []
    for cand in dataset_dir.rglob("*"):
        if cand.suffix.lower() not in _VIDEO_EXTENSIONS:
            continue
        try:
            if not cand.is_file():
                continue
            resolved = cand.resolve()
            if not follow_symlinks and not resolved.is_relative_to(resolved_root):
                continue
        except (OSError, ValueError):
            continue
        matched.append(resolved)
    matched.sort(key=lambda p: str(p))
    total_found = len(matched)
    if total_found <= max_videos:
        return matched, total_found, False

    # Round-robin by episode across ALL cameras so multi-camera sync stays evaluable
    by_ep: dict[int | None, list[Path]] = defaultdict(list)
    for vp in matched:
        ep_num = _parse_episode_from_video_name(vp)
        by_ep[ep_num].append(vp)
    selected: list[Path] = []
    for ep_key in sorted(by_ep.keys(), key=lambda x: (x is None, x if x is not None else 0)):
        cams = by_ep[ep_key]
        if len(selected) + len(cams) <= max_videos or not selected:
            selected.extend(cams[: max_videos - len(selected)])
        if len(selected) >= max_videos:
            break
    return selected, total_found, len(selected) < total_found


def _parse_camera_key(video_path: Path, root: Path) -> str:
    try:
        rel = video_path.relative_to(root)
    except ValueError:
        return video_path.stem
    parts = [p for p in rel.parts[:-1] if p.lower() != "videos"]
    return "/".join(parts) if parts else "default"


def _parse_episode_from_video_name(video_path: Path) -> int | None:
    m = _EPISODE_NUM_RE.search(video_path.stem)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _affected_episodes(
    spans: list[tuple[int, float, float]], windows: list[tuple[float, float]], fallback: int | None,
) -> list[int]:
    """Match half-open event intervals to v3 episode segments in one ordered scan."""
    if not spans:
        return [fallback] if fallback is not None else []
    windows.sort()
    affected = []
    current = 0
    for episode, start, end in spans:
        while current < len(windows) and windows[current][1] <= start:
            current += 1
        if current < len(windows) and windows[current][0] < end:
            affected.append(episode)
    return affected


def _parse_r_frame_rate(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            num, den = float(a), float(b)
            if den > 0 and 0 < num / den < math.inf:
                return num / den
        except ValueError:
            return None
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) and v > 0 else None
    except ValueError:
        return None


def _run_subprocess_bounded(
    cmd: list[str],
    *,
    timeout_s: float,
) -> tuple[int, str, str]:
    """Drain both pipes concurrently, bounding memory before decoding either stream."""
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc, ThreadPoolExecutor(max_workers=2) as readers:
        def read_pipe(pipe):
            data = pipe.read(_MAX_STDERR_BYTES + 1)
            if len(data) > _MAX_STDERR_BYTES:
                proc.kill()
                raise OSError("Media probe exceeded the output limit.")
            return data.decode("utf-8", errors="replace")

        try:
            stdout = readers.submit(read_pipe, proc.stdout)
            stderr = readers.submit(read_pipe, proc.stderr)
            proc.wait(timeout=timeout_s)
            return proc.returncode, stdout.result(), stderr.result()
        except BaseException:
            proc.kill()
            raise


class _RunningStats:
    """Welford online streaming stats (min/max/mean/std/count) in O(D) memory."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.count = [0] * dim
        self.min = [float("inf")] * dim
        self.max = [float("-inf")] * dim
        self.mean = [0.0] * dim
        self.m2 = [0.0] * dim

    def update(self, vec: list[float], mask: list[bool]) -> None:
        for d in range(min(self.dim, len(vec))):
            if not mask[d]:
                continue
            x = vec[d]
            if not math.isfinite(x):
                continue
            n = self.count[d] + 1
            self.count[d] = n
            if x < self.min[d]:
                self.min[d] = x
            if x > self.max[d]:
                self.max[d] = x
            delta = x - self.mean[d]
            self.mean[d] += delta / n
            delta2 = x - self.mean[d]
            self.m2[d] += delta * delta2

    def std(self, d: int) -> float:
        n = self.count[d]
        if n <= 0:
            return 0.0
        return math.sqrt(max(0.0, self.m2[d] / n))


def audit_lerobot_dataset_checks(
    frames: list[dict[str, Any]],
    *,
    dataset_dir: Path | None = None,
    source_coverage: dict[str, Any] | None = None,
    eval_episodes: set[int] | None = None,
    urdf_artifact: dict[str, Any] | None = None,
    check_video: bool = True,
    fps_tolerance_pct: float = 10.0,
    max_gripper_chatter_ratio: float = 0.08,
    gripper_dims: list[int] | None = None,
    action_space: str = "auto",
    follow_symlinks: bool = False,
) -> dict[str, Any]:
    """Run LR01-LR08 LeRobot dataset basics, kinematics, video quality & camera sync checks."""
    if not math.isfinite(fps_tolerance_pct) or fps_tolerance_pct < 0.0:
        raise ValueError(f"fps_tolerance_pct must be finite and >= 0, got {fps_tolerance_pct}")
    if not math.isfinite(max_gripper_chatter_ratio) or max_gripper_chatter_ratio < 0.0:
        raise ValueError(f"max_gripper_chatter_ratio must be finite and >= 0, got {max_gripper_chatter_ratio}")
    if action_space not in ("auto", "absolute", "delta"):
        raise ValueError(f"action_space must be 'auto', 'absolute', or 'delta', got {action_space!r}")

    findings: list[dict[str, Any]] = []
    extra_quarantine_reasons: dict[int, list[str]] = defaultdict(list)

    def add_finding(
        code: str,
        severity: str,
        title: str,
        detail: str,
        *,
        metrics: dict[str, Any] | None = None,
        examples: list[dict[str, Any]] | None = None,
    ) -> None:
        findings.append(
            {
                "code": code,
                "severity": severity,
                "title": title,
                "detail": detail,
                "metrics": metrics or {},
                "examples": (examples or [])[:10],
            }
        )

    def add_reason(ep_idx: int, reason: str) -> None:
        bucket = extra_quarantine_reasons[ep_idx]
        if reason not in bucket:
            bucket.append(reason)

    # Single-pass extraction (no raw frame dict retention -> low memory)
    records: list[dict[str, Any]] = []
    luma_events: list[tuple[int, int, float | None, bool]] = []
    max_luma_seen = 0.0
    cam_skew_examples: list[dict[str, Any]] = []
    saw_telemetry_video_fields = False

    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict):
            continue
        ep_raw = fr.get("episode_index")
        ep_idx = int(ep_raw) if _is_finite_num(ep_raw) and int(float(ep_raw)) >= 0 else 0
        fi_raw = fr.get("frame_index")
        fi = int(fi_raw) if _is_finite_num(fi_raw) else None
        ts = _opt_num(fr.get("timestamp"), fr.get("ts"), fr.get("time"))
        act_parsed = _extract_vector(fr.get("action"))
        st_parsed = _extract_vector(fr.get("observation.state"))
        records.append(
            {
                "row_idx": idx,
                "ep": ep_idx,
                "fi": fi,
                "ts": ts,
                "action": act_parsed[0] if act_parsed else None,
                "valid_a": act_parsed[1] if act_parsed else None,
                "state": st_parsed[0] if st_parsed else None,
                "valid_s": st_parsed[1] if st_parsed else None,
            }
        )

        # Extract LR08 telemetry metadata immediately
        bf = fr.get("black_frame")
        luma = _opt_num(fr.get("frame_luma_mean"), fr.get("luma_mean"))
        if isinstance(bf, bool) or luma is not None:
            saw_telemetry_video_fields = True
            if luma is not None and luma > max_luma_seen:
                max_luma_seen = luma
            if bf is True or luma is not None:
                luma_events.append((ep_idx, fi if fi is not None else idx, luma, bool(bf) if isinstance(bf, bool) else False))
        cam_ts = fr.get("camera_timestamps")
        if isinstance(cam_ts, dict) and len(cam_ts) >= 2:
            saw_telemetry_video_fields = True
            vals = [float(v) for v in cam_ts.values() if _is_finite_num(v)]
            if len(vals) >= 2:
                m_abs = max(abs(v) for v in vals)
                local_scale = 1e9 if m_abs > 1e16 else (1e6 if m_abs > 1e13 else (1e3 if m_abs > 1e11 else 1.0))
                skew_s = (max(vals) - min(vals)) / local_scale
                if skew_s > 0.10:
                    cam_skew_examples.append(
                        {
                            "episode_index": ep_idx,
                            "frame_index": fi if fi is not None else idx,
                            "skew_ms": _round_hu(skew_s * 1000.0, 2),
                        }
                    )

    action_records = [r for r in records if r["action"] is not None]
    ts_scale = _detect_timestamp_scale([r["ts"] for r in records], [r["ep"] for r in records])

    ep_groups_raw: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        ep_groups_raw[r["ep"]].append(r)

    # Sort each episode deterministically for delta checks, while preserving raw order checks for LR05
    ep_groups: dict[int, list[dict[str, Any]]] = {}
    ep_action_groups: dict[int, list[dict[str, Any]]] = {}
    for ep_id, recs in sorted(ep_groups_raw.items()):
        has_all_fi = all(r["fi"] is not None for r in recs)
        has_all_ts = all(r["ts"] is not None for r in recs)
        if has_all_fi:
            ordered = sorted(recs, key=lambda r: (r["fi"], r["row_idx"]))
        elif has_all_ts:
            ordered = sorted(recs, key=lambda r: (r["ts"], r["row_idx"]))
        else:
            ordered = list(recs)
        ep_groups[ep_id] = ordered
        act_recs = [r for r in ordered if r["action"] is not None]
        if act_recs:
            ep_action_groups[ep_id] = act_recs

    # Load optional meta/info.json, meta/stats.json, or LeRobot v2.1 meta/episodes_stats.jsonl
    info_path = _safe_child_path(dataset_dir, ["meta/info.json", "info.json"]) if dataset_dir else None
    stats_path = _safe_child_path(dataset_dir, ["meta/stats.json", "stats.json"]) if dataset_dir else None
    ep_stats_path = _safe_child_path(dataset_dir, ["meta/episodes_stats.jsonl", "episodes_stats.jsonl"]) if dataset_dir else None
    info_json = _load_json_dict(info_path)
    stats_json = _load_json_dict(stats_path)
    if stats_json is None and ep_stats_path is not None:
        stats_json = _load_aggregated_episodes_stats(ep_stats_path)

    layout = check_episode_layout(
        dataset_dir, info_json, frames, source_coverage, follow_symlinks=follow_symlinks
    )
    for path, parsed in ((info_path, info_json), (stats_path or ep_stats_path, stats_json)):
        if path is not None and parsed is None:
            layout.status = "INCOMPLETE"
            layout.issue("metadata_unreadable", file=path.name)
    if layout.issues:
        issue_summary = ", ".join(f"{k} ({n})" for k, n in sorted(layout.issues.items()))
        add_finding(
            "LR01", "ERROR" if layout.status == "FAIL" else "WARN",
            "Episode metadata does not match loaded files" if layout.status == "FAIL"
            else "Episode metadata checks are incomplete",
            f"{issue_summary}. Check meta/episodes and the referenced data or video shards.",
            metrics={"subtype": "episode_layout", "issues": dict(layout.issues)},
            examples=layout.examples,
        )

    action_names = _extract_feature_names(info_json, "action")
    state_names = _extract_feature_names(info_json, "observation.state")
    features = (info_json or {}).get("features")
    invalid_widths: set[str] = set()
    if isinstance(features, dict):
        for key in ("action", "observation.state"):
            feature = features.get(key)
            if not isinstance(feature, dict) or "shape" not in feature:
                continue
            shape = feature["shape"]
            if not (isinstance(shape, list) and len(shape) == 1 and type(shape[0]) is int and shape[0] > 0):
                add_finding("LR01", "ERROR", "Invalid vector shape",
                            f"Expected a one-dimensional {key} vector in info.json.",
                            metrics={"subtype": "invalid_declared_shape", "field": key})
                continue
            mismatches = []
            invalid_count = 0
            for row in records:
                vec = frames[row["row_idx"]].get(key)
                width = len(vec) if isinstance(vec, list) else None
                if width != shape[0]:
                    invalid_count += 1
                    if len(mismatches) < 10:
                        mismatches.append({
                            "field": key, "episode_index": row["ep"], "frame_index": row["fi"],
                            "row_index": row["row_idx"], "declared": shape[0], "observed": width,
                        })
            if mismatches:
                invalid_widths.add(key)
                add_finding("LR01", "ERROR", "Vector width differs from metadata",
                            f"{invalid_count} rows disagree with {key} shape {shape}.",
                            metrics={"subtype": "shape_mismatch", "field": key, "rows": invalid_count},
                            examples=mismatches)

    # Collect positive intra-episode dt values (seconds)
    ep_pos_dts: dict[int, list[float]] = defaultdict(list)
    all_pos_dts: list[float] = []
    for ep_id, recs in ep_groups.items():
        for i in range(1, len(recs)):
            t0, t1 = recs[i - 1]["ts"], recs[i]["ts"]
            if t0 is not None and t1 is not None and t1 > t0:
                dt_s = (t1 - t0) / ts_scale
                ep_pos_dts[ep_id].append(dt_s)
                all_pos_dts.append(dt_s)

    global_median_dt = statistics.median(all_pos_dts) if all_pos_dts else None
    measured_hz = (1.0 / global_median_dt) if (global_median_dt is not None and global_median_dt > 0) else None

    # --- LR01: FPS & metadata count mismatch ---
    declared_fps = _opt_num(info_json.get("fps")) if info_json else None
    if declared_fps is not None and declared_fps > 0 and measured_hz is not None:
        pct_diff = abs(measured_hz - declared_fps) / declared_fps * 100.0
        if pct_diff > fps_tolerance_pct and not math.isclose(pct_diff, fps_tolerance_pct, abs_tol=1e-10):
            add_finding(
                "LR01",
                "ERROR",
                "FPS Metadata Mismatch",
                f"Declared info.json fps={_round_hu(declared_fps, 2)} Hz differs from measured "
                f"{_round_hu(measured_hz, 2)} Hz ({_round_hu(pct_diff, 1)}% > {fps_tolerance_pct:.1f}%).",
                metrics={
                    "subtype": "fps_metadata_mismatch",
                    "declared_fps": _round_hu(declared_fps, 3),
                    "measured_hz": _round_hu(measured_hz, 3),
                    "pct_diff": _round_hu(pct_diff, 2),
                },
            )
    if info_json and records and layout.status == "NOT_APPLICABLE":
        decl_eps = _opt_num(info_json.get("total_episodes"))
        if decl_eps is not None and int(decl_eps) != len(ep_groups):
            add_finding(
                "LR01",
                "WARN",
                "Episode Count Metadata Mismatch",
                f"info.json total_episodes={int(decl_eps)} differs from loaded episode count={len(ep_groups)}.",
                metrics={"subtype": "total_episodes_mismatch", "declared": int(decl_eps), "loaded": len(ep_groups)},
            )
        decl_frames = _opt_num(info_json.get("total_frames"))
        if decl_frames is not None and int(decl_frames) != len(records):
            add_finding(
                "LR01",
                "WARN",
                "Frame Count Metadata Mismatch",
                f"info.json total_frames={int(decl_frames)} differs from loaded frame count={len(records)}.",
                metrics={"subtype": "total_frames_mismatch", "declared": int(decl_frames), "loaded": len(records)},
            )

    # --- LR02: Normalization stats test leakage & drift (streaming O(D)) ---
    if layout.statistics.rows and any(
        finding["metrics"].get("subtype") in {"invalid_declared_shape", "shape_mismatch"}
        for finding in findings
    ):
        layout.statistics.skipped["invalid_declared_shape"] += 1
    episode_statistics = layout.statistics.summary(layout.status)
    if episode_statistics["float32_provenance"]:
        add_finding(
            "LR02", "WARN", "Review per-episode arithmetic precision",
            "Stored means and population standard deviations match sequential float32 arithmetic "
            "across multiple episodes. Correct float32 software can also produce this pattern. "
            "Compare against higher-precision statistics before deciding whether the difference matters. "
            "The evidence cannot identify a converter or establish data corruption.",
            metrics={
                "subtype": "float32_provenance",
                "model": "sequential_float32_population",
                "distinctive_axes": layout.statistics.distinctive_axes,
                "distinctive_episodes": layout.statistics.distinctive_episodes,
                "max_absolute_error": layout.statistics.max_absolute_error,
                "max_minimum_float32_steps": layout.statistics.max_steps,
            },
            examples=layout.statistics.examples,
        )
    if episode_statistics["moment_drift_count"]:
        add_finding(
            "LR02", "WARN", "Per-episode moments differ from recorded samples",
            "Review the stored mean and population standard deviation for these episodes. "
            "Check the feature units and source rows before recalculating normalization statistics.",
            metrics={"subtype": "episode_moment_drift", "count": layout.statistics.drift_count},
            examples=layout.statistics.drift_examples,
        )
    max_ep_bound = (max(ep_groups.keys()) + 1) if ep_groups else None
    if eval_episodes is not None:
        eff_eval_eps = set(eval_episodes)
    else:
        eff_eval_eps = _extract_eval_episodes_from_info(info_json, max_episode_bound=max_ep_bound)

    if stats_json and (source_coverage is None or source_coverage["status"] == "complete"):
        for feature_key, vec_key, valid_key in (
            ("action", "action", "valid_a"),
            ("observation.state", "state", "valid_s"),
        ):
            feat_stats = stats_json.get(feature_key)
            if feature_key in invalid_widths or not isinstance(feat_stats, dict):
                continue
            stat_min = _extract_stat_vector(feat_stats, "min")
            stat_max = _extract_stat_vector(feat_stats, "max")
            stat_mean = _extract_stat_vector(feat_stats, "mean")
            stat_std = _extract_stat_vector(feat_stats, "std")
            stat_count = _extract_stat_count(feat_stats)

            feat_rows = [r for r in records if r[vec_key] is not None]
            if not feat_rows:
                continue
            data_dim = min(len(r[vec_key]) for r in feat_rows if r[vec_key] is not None)

            # Validate EVERY stat vector length independently (zero IndexError)
            dim_mismatch = False
            for sname, svec in (("min", stat_min), ("max", stat_max), ("mean", stat_mean), ("std", stat_std)):
                if svec is not None and len(svec) != data_dim:
                    add_finding(
                        "LR02",
                        "ERROR",
                        "Normalization Stats Dim Mismatch",
                        f"stats '{feature_key}.{sname}' has {len(svec)} dims, but loaded frames have {data_dim} dims.",
                        metrics={"subtype": "stats_dim_mismatch", "feature": feature_key, "stat": sname, "stats_dim": len(svec), "data_dim": data_dim},
                    )
                    dim_mismatch = True
            if dim_mismatch:
                continue

            all_rs = _RunningStats(data_dim)
            train_rs = _RunningStats(data_dim)
            eval_count = 0
            for r in feat_rows:
                vec = r[vec_key]
                mask = r[valid_key]
                if vec is None or mask is None:
                    continue
                all_rs.update(vec, mask)
                if r["ep"] in eff_eval_eps:
                    eval_count += 1
                else:
                    train_rs.update(vec, mask)

            has_split = bool(eff_eval_eps) and eval_count > 0 and any(c > 0 for c in train_rs.count)
            total_valid_count = max(all_rs.count) if all_rs.count else 0
            train_valid_count = max(train_rs.count) if train_rs.count else 0

            leakage_examples: list[dict[str, Any]] = []
            drift_examples: list[dict[str, Any]] = []
            moment_examples: list[dict[str, Any]] = []

            if has_split and stat_count is not None and total_valid_count != train_valid_count:
                if stat_count == total_valid_count:
                    leakage_examples.append(
                        {
                            "feature": feature_key,
                            "dim": -1,
                            "stat": "count",
                            "stats_value": stat_count,
                            "train_value": train_valid_count,
                            "all_value": total_valid_count,
                        }
                    )

            for d in range(data_dim):
                if all_rs.count[d] == 0:
                    continue
                a_min, a_max, a_mean, a_std = all_rs.min[d], all_rs.max[d], all_rs.mean[d], all_rs.std(d)
                t_min, t_max, t_mean, t_std = (
                    (train_rs.min[d], train_rs.max[d], train_rs.mean[d], train_rs.std(d))
                    if (has_split and train_rs.count[d] > 0)
                    else (a_min, a_max, a_mean, a_std)
                )

                if has_split and train_rs.count[d] > 0:
                    tol = 1e-3
                    if stat_min is not None and abs(a_min - t_min) > tol:
                        err_all = abs(stat_min[d] - a_min)
                        err_tr = abs(stat_min[d] - t_min)
                        if err_all <= tol and err_tr > tol:
                            leakage_examples.append(
                                {"feature": feature_key, "dim": d, "stat": "min", "stats_value": _round_hu(stat_min[d], 4), "train_value": _round_hu(t_min, 4), "all_value": _round_hu(a_min, 4)}
                            )
                    if stat_max is not None and abs(a_max - t_max) > tol:
                        err_all = abs(stat_max[d] - a_max)
                        err_tr = abs(stat_max[d] - t_max)
                        if err_all <= tol and err_tr > tol:
                            leakage_examples.append(
                                {"feature": feature_key, "dim": d, "stat": "max", "stats_value": _round_hu(stat_max[d], 4), "train_value": _round_hu(t_max, 4), "all_value": _round_hu(a_max, 4)}
                            )
                    if stat_mean is not None and abs(a_mean - t_mean) > tol:
                        err_all = abs(stat_mean[d] - a_mean)
                        err_tr = abs(stat_mean[d] - t_mean)
                        if err_all <= max(tol, 0.1 * abs(a_mean - t_mean)) and err_tr > max(tol, 0.5 * abs(a_mean - t_mean)):
                            leakage_examples.append(
                                {"feature": feature_key, "dim": d, "stat": "mean", "stats_value": _round_hu(stat_mean[d], 4), "train_value": _round_hu(t_mean, 4), "all_value": _round_hu(a_mean, 4)}
                            )
                    if stat_std is not None and abs(a_std - t_std) > tol:
                        err_all = abs(stat_std[d] - a_std)
                        err_tr = abs(stat_std[d] - t_std)
                        if err_all <= max(tol, 0.1 * abs(a_std - t_std)) and err_tr > max(tol, 0.5 * abs(a_std - t_std)):
                            leakage_examples.append(
                                {"feature": feature_key, "dim": d, "stat": "std", "stats_value": _round_hu(stat_std[d], 4), "train_value": _round_hu(t_std, 4), "all_value": _round_hu(a_std, 4)}
                            )

                # Compare drift against TRAIN split when split exists (avoid false positive on clean train-only stats!)
                ref_min, ref_max = (t_min, t_max) if has_split else (a_min, a_max)
                # A converter can change the mean or standard deviation while
                # preserving extrema. Ignore float32 noise on constant channels.
                sample_count = train_rs.count[d] if has_split else all_rs.count[d]
                if sample_count >= 16:
                    numeric_floor = max(1.0, abs(ref_min), abs(ref_max)) * 1e-5
                    tolerance = max(numeric_floor, 0.05 * t_std)
                    for label, stored, observed in (("mean", stat_mean, t_mean), ("std", stat_std, t_std)):
                        if stored is not None and abs(stored[d] - observed) > tolerance:
                            moment_examples.append({
                                "field": feature_key, "dim": d, "stat": label,
                                "stored": _round_hu(stored[d], 6), "observed": _round_hu(observed, 6),
                                "sample_count": sample_count, "tolerance": _round_hu(tolerance, 6),
                            })
                if stat_min is not None and stat_max is not None:
                    s_span = stat_max[d] - stat_min[d]
                    d_span = ref_max - ref_min
                    if d_span > 1e-2 and abs(s_span - d_span) / d_span > 0.15:
                        drift_examples.append(
                            {"feature": feature_key, "dim": d, "stats_span": _round_hu(s_span, 4), "data_span": _round_hu(d_span, 4)}
                        )

            if leakage_examples:
                add_finding(
                    "LR02",
                    "ERROR",
                    "Normalization Stats Test Leakage",
                    f"normalization stats '{feature_key}' match all-split statistics including eval episodes "
                    f"{sorted(eff_eval_eps)[:10]} instead of train-only data (norm_stats_test_leakage).",
                    metrics={
                        "feature": feature_key,
                        "subtype": "norm_stats_test_leakage",
                        "eval_episodes": sorted(eff_eval_eps)[:20],
                    },
                    examples=leakage_examples,
                )
            elif moment_examples:
                add_finding(
                    "LR02", "WARN", "Normalization moments differ from the data",
                    f"Recompute {feature_key} mean and standard deviation for the intended training split. "
                    f"{len(moment_examples)} stored values differ from the observed distribution.",
                    metrics={"feature": feature_key, "subtype": "normalization_moment_drift",
                             "reference": "training_split" if has_split else "loaded_dataset"},
                    examples=moment_examples,
                )
            elif drift_examples:
                add_finding(
                    "LR02",
                    "WARN",
                    "Normalization Stats Range Drift",
                    f"normalization stats '{feature_key}' range diverges from observed "
                    f"{'train' if has_split else 'dataset'} range by >15% on {len(drift_examples)} dimension(s).",
                    metrics={"feature": feature_key, "subtype": "norm_stats_drift"},
                    examples=drift_examples,
                )

    # Detect gripper dims (info.json names first, then heuristic)
    detected_gripper_dims: list[int] = []
    if action_records:
        base_action_dim = min(len(r["action"]) for r in action_records if r["action"] is not None)
        detected_gripper_dims = _detect_gripper_dims(
            action_records,
            base_action_dim,
            gripper_dims,
            feature_names=action_names,
        )
    else:
        base_action_dim = 0

    # Evaluate the command convention before interpreting gripper reversals.
    velocity_dims = [
        d for d, name in enumerate(action_names[:base_action_dim])
        if re.search(r"(?:^|[._/])(?:vel|velocity|speed|cmd_vel)(?:$|[._/])", name, re.I)
    ]
    detected_gripper_dims = [d for d in detected_gripper_dims if d not in velocity_dims]
    paired_rows = [r for r in records if r["action"] is not None and r["state"] is not None]
    detected_action_space = action_space
    if paired_rows:
        gripper_set = set(detected_gripper_dims)
        pair_dim = min(min(len(r["action"]), len(r["state"])) for r in paired_rows)
        cont_pair_dims = [d for d in range(pair_dim) if d not in gripper_set and d not in velocity_dims]

        # Precompute per-episode paired rows once (avoids O(D * E * N))
        ep_paired: list[list[dict[str, Any]]] = [
            [r for r in recs if r["action"] is not None and r["state"] is not None]
            for recs in ep_groups.values()
        ]

        # Auto-detect delta / velocity action space to avoid false positives on OpenVLA/RT-1/Octo datasets
        if detected_action_space == "auto" and cont_pair_dims:
            delta_votes = 0
            abs_votes = 0
            for d in cont_pair_dims:
                a_all = [r["action"][d] for r in paired_rows if d < len(r["action"]) and r["valid_a"][d] and d < len(r["state"]) and r["valid_s"][d]]
                s_all = [r["state"][d] for r in paired_rows if d < len(r["action"]) and r["valid_a"][d] and d < len(r["state"]) and r["valid_s"][d]]
                if len(a_all) < 6:
                    continue
                span_a = max(a_all) - min(a_all)
                span_s = max(s_all) - min(s_all)
                if span_a <= 1e-4 or span_s <= 1e-4:
                    continue
                act_seq: list[float] = []
                ds_seq: list[float] = []
                for pr in ep_paired:
                    for i in range(len(pr) - 1):
                        if d < len(pr[i]["action"]) and d < len(pr[i]["state"]) and d < len(pr[i + 1]["state"]):
                            if pr[i]["valid_a"][d] and pr[i]["valid_s"][d] and pr[i + 1]["valid_s"][d]:
                                act_seq.append(pr[i]["action"][d])
                                ds_seq.append(pr[i + 1]["state"][d] - pr[i]["state"][d])
                c_delta = _pearson_corr(act_seq, ds_seq)
                c_abs = _pearson_corr(a_all, s_all)
                mean_a_abs = abs(sum(a_all) / len(a_all))
                is_delta_like = (
                    (c_delta is not None and c_delta > 0.5 and (c_abs is None or c_abs < 0.35))
                    or (span_a < 0.15 * span_s and mean_a_abs < 0.15 * span_s and c_delta is not None and c_delta > 0.3)
                )
                if is_delta_like:
                    delta_votes += 1
                elif c_abs is not None and c_abs > 0.7:
                    abs_votes += 1
            detected_action_space = "delta" if (delta_votes > 0 and delta_votes >= abs_votes) else "absolute"

    # Continuous delta commands routinely change sign near zero. Binary
    # open/close controls remain interpretable even on a delta-controlled arm.
    position_grippers = [
        d for d in detected_gripper_dims if detected_action_space != "delta" or
        len({round(r["action"][d],3) for r in action_records if r["valid_a"][d]}) <= 3
    ]

    # --- LR03: Early-ending / truncated gripper episodes (checks ALL detected gripper dims) ---
    if position_grippers and len(ep_action_groups) >= 3:
        early_eps_all: set[int] = set()
        early_examples: list[dict[str, Any]] = []
        for g_dim in position_grippers:
            global_g_vals = [r["action"][g_dim] for r in action_records if r["valid_a"][g_dim]]
            if not global_g_vals:
                continue
            global_span = max(global_g_vals) - min(global_g_vals)
            global_mid = (max(global_g_vals) + min(global_g_vals)) / 2.0
            if global_span <= 1e-3:
                continue
            ep_g_stats: dict[int, tuple[int, float, int]] = {}
            transition_eps = 0
            end_sides: list[int] = []
            for ep_id, recs in ep_action_groups.items():
                gv = [r["action"][g_dim] for r in recs if r["valid_a"][g_dim]]
                if not gv:
                    continue
                span = max(gv) - min(gv)
                if span > 0.25 * global_span:
                    transition_eps += 1
                side = 1 if gv[-1] >= global_mid else 0
                end_sides.append(side)
                ep_g_stats[ep_id] = (len(recs), span, side)
            if len(ep_g_stats) < 3:
                continue
            med_len = statistics.median([v[0] for v in ep_g_stats.values()])
            has_transition_frac = transition_eps / len(ep_g_stats)
            side1_frac = sum(end_sides) / len(end_sides)
            modal_side = 1 if side1_frac >= 0.5 else 0
            modal_frac = max(side1_frac, 1.0 - side1_frac)
            for ep_id, (elen, span, side) in sorted(ep_g_stats.items()):
                short_half = med_len > 0 and elen < 0.5 * med_len
                no_transition = has_transition_frac >= 0.60 and span < 0.15 * global_span and elen < 0.85 * med_len
                opp_terminal_short = modal_frac >= 0.70 and side != modal_side and med_len > 0 and elen < 0.85 * med_len
                if short_half or no_transition or opp_terminal_short:
                    early_eps_all.add(ep_id)
                    add_reason(ep_id, "early_ending_gripper")
                    early_examples.append({"episode_index": ep_id, "gripper_dim": g_dim, "frame_count": elen})
        if early_eps_all:
            n_eps = len(ep_action_groups)
            pct = (100.0 * len(early_eps_all) / n_eps) if n_eps else 0.0
            add_finding(
                "LR03",
                "ERROR" if pct >= 10.0 else "WARN",
                "Early-Ending Gripper Episodes",
                f"{len(early_eps_all)}/{n_eps} episode(s) ({_round_hu(pct, 1)}%) show truncated length or "
                f"missing/incomplete gripper transition across dim(s) {position_grippers}.",
                metrics={
                    "gripper_dims": position_grippers,
                    "early_ending_gripper_count": len(early_eps_all),
                    "early_ending_gripper_pct": _round_hu(pct, 2),
                    "episode_indices": sorted(early_eps_all)[:20],
                },
                examples=early_examples[:10],
            )

    # --- LR04: Gripper chatter (time-based reversal window + sliding 1s burst check) ---
    if position_grippers:
        chatter_examples: list[dict[str, Any]] = []
        chatter_eps: set[int] = set()
        partial_cycles: list[dict[str, Any]] = []
        for g_dim in position_grippers:
            g_vals_all = [r["action"][g_dim] for r in action_records if r["valid_a"][g_dim]]
            g_span = (max(g_vals_all) - min(g_vals_all)) if g_vals_all else 0.0
            if g_span <= 0:
                continue
            low, high = min(g_vals_all), max(g_vals_all)
            for ep_id, recs in ep_action_groups.items():
                if len(recs) < 4:
                    continue
                toggle_frames, toggle_times, partial = _gripper_cycles(recs, g_dim, low, high, ts_scale)
                rapid_toggles = len(toggle_frames)
                ratio = rapid_toggles / max(1, len(recs) - 2)
                burst_in_1s = False
                if len(toggle_times) >= 3:
                    left = 0
                    for right in range(len(toggle_times)):
                        while toggle_times[right] - toggle_times[left] > 1.0:
                            left += 1
                        if (right - left + 1) >= 3:
                            burst_in_1s = True
                            break
                if rapid_toggles >= 3 and (ratio >= max_gripper_chatter_ratio or burst_in_1s):
                    chatter_eps.add(ep_id)
                    add_reason(ep_id, "gripper_chatter")
                    chatter_examples.append(
                        {
                            "episode_index": ep_id,
                            "dim": g_dim,
                            "rapid_toggles": rapid_toggles,
                            "chatter_ratio": _round_hu(ratio, 4),
                            "burst_in_1s": burst_in_1s,
                            "frame_indices": toggle_frames[:10],
                        }
                    )
                elif partial:
                    partial_cycles.append({"episode_index":ep_id, "dim":g_dim, "frame_indices":partial})
        if partial_cycles:
            add_finding(
                "LR04", "WARN", "Repeated partial gripper movement",
                "A gripper repeatedly returned to two positions without full-range toggles. "
                "Check for intended partial grasps or command oscillation.",
                metrics={"subtype":"partial_gripper_cycles",
                         "episode_indices":sorted({e["episode_index"] for e in partial_cycles})[:20]},
                examples=partial_cycles,
            )
        if chatter_examples:
            chatter_examples.sort(key=lambda e: (-e["rapid_toggles"], e["episode_index"]))
            add_finding(
                "LR04",
                "ERROR",
                "Gripper Chatter Detected",
                f"{len(chatter_eps)} episode(s) show rapid gripper reversals exceeding chatter threshold.",
                metrics={
                    "episode_indices": sorted(chatter_eps)[:20],
                    "max_gripper_chatter_ratio": max_gripper_chatter_ratio,
                },
                examples=chatter_examples,
            )

    # --- LR05: Frame drops, index duplicates/reversals, and jitter triage ---
    gap_examples: list[dict[str, Any]] = []
    jitter_examples: list[dict[str, Any]] = []
    gap_eps: set[int] = set()
    jitter_eps: set[int] = set()
    total_ts_gaps = 0
    total_fi_skips = 0
    total_fi_dups = 0
    total_fi_revs = 0
    off_grid: list[dict[str, Any]] = []
    for ep_id, raw_recs in sorted(ep_groups_raw.items()):
        ep_med_dt = statistics.median(ep_pos_dts[ep_id]) if ep_pos_dts[ep_id] else global_median_dt
        ep_hard_issues = 0
        ep_mild_jitters: list[dict[str, Any]] = []
        grid_errors = 0
        grid_samples = 0
        worst_error = 0.0
        worst_frame = None
        for i in range(1, len(raw_recs)):
            prev_r, cur_r = raw_recs[i - 1], raw_recs[i]
            ts_gap = False
            ts_severe = False
            dt_ms = 0.0
            if prev_r["ts"] is not None and cur_r["ts"] is not None:
                dt_s = (cur_r["ts"] - prev_r["ts"]) / ts_scale
                if declared_fps and declared_fps > 0 and dt_s > 0:
                    relative_error = abs(dt_s * declared_fps - 1.0)
                    grid_samples += 1
                    if relative_error > fps_tolerance_pct / 100.0 + 1e-6:
                        grid_errors += 1
                        if relative_error > worst_error:
                            worst_error = relative_error
                            worst_frame = cur_r
                if dt_s <= 0:
                    ts_gap = True
                    ts_severe = True
                    dt_ms = dt_s * 1000.0
                    total_ts_gaps += 1
                elif ep_med_dt and dt_s > 2.5 * ep_med_dt:
                    ts_gap = True
                    ts_severe = dt_s > 4.0 * ep_med_dt
                    dt_ms = dt_s * 1000.0
                    total_ts_gaps += 1
            fi_issue = ""
            if prev_r["fi"] is not None and cur_r["fi"] is not None:
                df = cur_r["fi"] - prev_r["fi"]
                if df > 1:
                    fi_issue = "index_skip"
                    total_fi_skips += 1
                elif df == 0:
                    fi_issue = "index_duplicate"
                    total_fi_dups += 1
                elif df < 0:
                    fi_issue = "index_reversal"
                    total_fi_revs += 1

            if fi_issue or ts_severe:
                ep_hard_issues += 1
                kind = f"timestamp_gap+{fi_issue}" if (ts_gap and fi_issue) else (fi_issue or "timestamp_gap")
                gap_examples.append(
                    {
                        "episode_index": ep_id,
                        "frame_index": cur_r["fi"] if cur_r["fi"] is not None else i,
                        "timestamp": cur_r["ts"],
                        "dt_ms": _round_hu(dt_ms, 2),
                        "kind": kind,
                    }
                )
            elif ts_gap:
                ep_mild_jitters.append(
                    {
                        "episode_index": ep_id,
                        "frame_index": cur_r["fi"] if cur_r["fi"] is not None else i,
                        "timestamp": cur_r["ts"],
                        "dt_ms": _round_hu(dt_ms, 2),
                        "kind": "timing_jitter",
                    }
                )

        if worst_frame and grid_errors >= max(3, grid_samples * 0.2):
            off_grid.append({"episode_index": ep_id, "frame_index": worst_frame["fi"],
                             "row_index": worst_frame["row_idx"], "field": "timestamp",
                             "max_deviation_pct": _round_hu(worst_error * 100, 2),
                             "off_grid_intervals": grid_errors, "intervals": grid_samples})
        if ep_hard_issues > 0 or len(ep_mild_jitters) >= 2:
            gap_eps.add(ep_id)
            add_reason(ep_id, "frame_drop_gap")
            gap_examples.extend(ep_mild_jitters)
        elif ep_mild_jitters:
            jitter_eps.add(ep_id)
            jitter_examples.extend(ep_mild_jitters)

    if gap_examples:
        add_finding(
            "LR05",
            "ERROR",
            "Frame Drops & Timestamp Gaps",
            f"Detected {total_ts_gaps} timestamp gap(s), {total_fi_skips} frame_index skip(s), "
            f"{total_fi_dups} duplicate(s), and {total_fi_revs} reversal(s) across {len(gap_eps)} episode(s).",
            metrics={
                "timestamp_gap_count": total_ts_gaps,
                "frame_index_skip_count": total_fi_skips,
                "frame_index_duplicate_count": total_fi_dups,
                "frame_index_reversal_count": total_fi_revs,
                "episode_indices": sorted(gap_eps)[:20],
            },
            examples=gap_examples,
        )
    elif jitter_examples:
        add_finding(
            "LR05",
            "WARN",
            "Isolated Timing Jitter",
            f"Detected {len(jitter_examples)} isolated mild timing jitter event(s) with contiguous frame indices.",
            metrics={"subtype": "timing_jitter", "episode_indices": sorted(jitter_eps)[:20]},
            examples=jitter_examples,
        )
    if off_grid and declared_fps and measured_hz and abs(measured_hz / declared_fps - 1) <= fps_tolerance_pct / 100 + 1e-6:
        add_finding("LR05", "WARN", "Uneven sampling intervals",
                    f"{len(off_grid)} episodes repeatedly miss the declared sample interval. "
                    "Check the recording clock before interpreting action derivatives.",
                    metrics={"subtype": "timestamp_grid", "declared_fps": declared_fps,
                             "episode_indices": [x["episode_index"] for x in off_grid[:20]]},
                    examples=off_grid)

    # --- LR06: Action-space auto-detection, state-action mismatch & name-based URDF pos/vel limits ---
    if paired_rows:
        dim_mismatch_rows = [r for r in paired_rows if len(r["action"]) != len(r["state"])]
        if dim_mismatch_rows:
            a_len = len(dim_mismatch_rows[0]["action"])
            s_len = len(dim_mismatch_rows[0]["state"])
            declared_velocity = (
                bool(velocity_dims) and len(action_names) == a_len and len(state_names) == s_len
                and [n for i,n in enumerate(action_names) if i not in velocity_dims] == state_names
            )
            sev = "INFO" if declared_velocity else "ERROR" if abs(a_len - s_len) > 1 else "WARN"
            add_finding(
                "LR06",
                sev,
                "Separate velocity commands" if declared_velocity else "State-Action Dimension Mismatch",
                f"action has {a_len} dims while observation.state has {s_len} dims in {len(dim_mismatch_rows)} frame(s).",
                metrics={"subtype": "declared_velocity_commands" if declared_velocity else "state_action_dim_mismatch",
                         "action_dim": a_len, "state_dim": s_len},
            )

        if detected_action_space == "absolute":
            unit_examples: list[dict[str, Any]] = []
            inv_examples: list[dict[str, Any]] = []
            range_examples: list[dict[str, Any]] = []
            frozen, offsets = _named_joint_signals(ep_paired, action_names, state_names, cont_pair_dims)
            if frozen:
                add_finding(
                    "LR06", "WARN", "Constant signal while the paired joint moves",
                    f"{len(frozen)} joint and episode pairs have one constant command or measurement. "
                    "Review intentional holds and encoder feedback before training.",
                    metrics={"subtype": "constant_paired_signal",
                             "episode_indices": sorted({e["episode_index"] for e in frozen})[:20]},
                    examples=frozen,
                )
            if offsets:
                add_finding(
                    "LR06", "WARN", "Persistent command and state offset",
                    f"{len(offsets)} named joints move together with a consistent offset. "
                    "Check calibration, timing and units.",
                    metrics={"subtype": "systematic_position_offset",
                             "joints": [e["joint"] for e in offsets[:20]]},
                    examples=offsets,
                )

            for d in cont_pair_dims:
                a_vals = [r["action"][d] for r in paired_rows if d < len(r["action"]) and d < len(r["state"]) and r["valid_a"][d] and r["valid_s"][d]]
                s_vals = [r["state"][d] for r in paired_rows if d < len(r["action"]) and d < len(r["state"]) and r["valid_a"][d] and r["valid_s"][d]]
                if len(a_vals) < 4:
                    continue
                span_a = max(a_vals) - min(a_vals)
                span_s = max(s_vals) - min(s_vals)
                if span_a > 1e-3 and span_s > 1e-3:
                    ratio = max(span_a, span_s) / min(span_a, span_s)
                    if ratio > 10.0:
                        unit_examples.append(
                            {"dim": d, "action_span": _round_hu(span_a, 4), "state_span": _round_hu(span_s, 4), "ratio": _round_hu(ratio, 2)}
                        )
                    elif span_a > 0.2 and span_a > 1.35 * span_s:
                        range_examples.append(
                            {"dim": d, "action_span": _round_hu(span_a, 4), "state_span": _round_hu(span_s, 4), "excess_pct": _round_hu((span_a / span_s - 1.0) * 100.0, 1)}
                        )

                da0: list[float] = []
                ds0: list[float] = []
                da1: list[float] = []
                ds1: list[float] = []
                for pr in ep_paired:
                    for i in range(1, len(pr)):
                        if d >= len(pr[i]["action"]) or d >= len(pr[i - 1]["action"]) or d >= len(pr[i]["state"]) or d >= len(pr[i - 1]["state"]):
                            continue
                        if not (pr[i - 1]["valid_a"][d] and pr[i]["valid_a"][d] and pr[i - 1]["valid_s"][d] and pr[i]["valid_s"][d]):
                            continue
                        da = pr[i]["action"][d] - pr[i - 1]["action"][d]
                        ds = pr[i]["state"][d] - pr[i - 1]["state"][d]
                        if abs(da) > 1e-5 or abs(ds) > 1e-5:
                            da0.append(da)
                            ds0.append(ds)
                    for i in range(2, len(pr)):
                        if d >= len(pr[i - 1]["action"]) or d >= len(pr[i - 2]["action"]) or d >= len(pr[i]["state"]) or d >= len(pr[i - 1]["state"]):
                            continue
                        if not (pr[i - 2]["valid_a"][d] and pr[i - 1]["valid_a"][d] and pr[i - 1]["valid_s"][d] and pr[i]["valid_s"][d]):
                            continue
                        da = pr[i - 1]["action"][d] - pr[i - 2]["action"][d]
                        ds = pr[i]["state"][d] - pr[i - 1]["state"][d]
                        if abs(da) > 1e-5 or abs(ds) > 1e-5:
                            da1.append(da)
                            ds1.append(ds)
                if len(da0) >= 10:
                    c0 = _pearson_corr(da0, ds0)
                    c1 = _pearson_corr(da1, ds1) if len(da1) >= 10 else None
                    cands = [c for c in (c0, c1) if c is not None]
                    if cands and max(cands) < -0.5:
                        inv_examples.append(
                            {"dim": d, "corr_lag0": _round_hu(c0, 3) if c0 is not None else None, "corr_lag1": _round_hu(c1, 3) if c1 is not None else None, "transitions": len(da0)}
                        )

            if unit_examples:
                add_finding(
                    "LR06",
                    "ERROR",
                    "State-Action Unit Scale Mismatch",
                    f"Detected >10x span ratio between action and observation.state on {len(unit_examples)} dim(s).",
                    metrics={"subtype": "unit_scale_mismatch"},
                    examples=unit_examples,
                )
            if inv_examples:
                add_finding(
                    "LR06",
                    "ERROR",
                    "Inverted Kinematics Sign",
                    f"Action deltas correlate negatively (<-0.5) with state deltas on {len(inv_examples)} dim(s).",
                    metrics={"subtype": "inverted_kinematics_sign"},
                    examples=inv_examples,
                )
            if range_examples and not unit_examples:
                add_finding(
                    "LR06",
                    "WARN",
                    "Leader-Follower Range Mismatch",
                    f"Action span exceeds observation.state span by >35% on {len(range_examples)} continuous dim(s).",
                    metrics={"subtype": "leader_follower_range_mismatch"},
                    examples=range_examples,
                )

    # URDF/MJCF trajectory joint limit breach check (name-based when info.json names exist!)
    joint_limits = (urdf_artifact or {}).get("joint_limits") if isinstance(urdf_artifact, dict) else None
    if isinstance(joint_limits, list) and joint_limits:
        valid_jls = [jl for jl in joint_limits if isinstance(jl, dict)]
        jl_by_name = {str(jl.get("name")): jl for jl in valid_jls if jl.get("name")}

        def _limit_for(source_name: str, d: int) -> dict[str, Any] | None:
            names = action_names if source_name == "action" else state_names
            if names and d < len(names):
                nm = names[d]
                if nm in jl_by_name:
                    return jl_by_name[nm]
                # Try normalized match stripping ".pos" / ".vel" suffix
                base_nm = nm.split(".", 1)[0]
                if base_nm in jl_by_name:
                    return jl_by_name[base_nm]
                return None
            return valid_jls[d] if d < len(valid_jls) else None

        tol = 1e-4
        breach_count = 0
        vel_breach_count = 0
        breach_eps: set[int] = set()
        breach_candidates: list[tuple[float, dict[str, Any]]] = []
        worst_joint = ""
        worst_excess = 0.0

        for ep_id, recs in ep_groups.items():
            for i, r in enumerate(recs):
                for source_name, vec_key, valid_key in (
                    ("action", "action", "valid_a"),
                    ("observation.state", "state", "valid_s"),
                ):
                    if source_name == "action" and detected_action_space == "delta":
                        continue
                    vec = r[vec_key]
                    val_mask = r[valid_key]
                    if vec is None or val_mask is None:
                        continue
                    for d in range(len(vec)):
                        if not val_mask[d]:
                            continue
                        jl = _limit_for(source_name, d)
                        if jl is None:
                            continue
                        lo = _opt_num(jl.get("lower"))
                        hi = _opt_num(jl.get("upper"))
                        vel_lim = _opt_num(jl.get("velocity"))
                        v = vec[d]
                        excess = 0.0
                        if lo is not None and hi is not None and lo <= hi:
                            if v < lo - tol:
                                excess = lo - v
                            elif v > hi + tol:
                                excess = v - hi
                        elif lo is not None and hi is None and v < lo - tol:
                            excess = lo - v
                        elif hi is not None and lo is None and v > hi + tol:
                            excess = v - hi
                        jname = str(jl.get("name") or f"joint_{d}")
                        if excess > 0.0:
                            breach_count += 1
                            breach_eps.add(ep_id)
                            add_reason(ep_id, "urdf_joint_limit_violation")
                            if excess > worst_excess:
                                worst_excess = excess
                                worst_joint = jname
                            breach_candidates.append(
                                (
                                    excess,
                                    {
                                        "episode_index": ep_id,
                                        "frame_index": r["fi"] if r["fi"] is not None else r["row_idx"],
                                        "source": source_name,
                                        "joint": jname,
                                        "kind": "position",
                                        "value": _round_hu(v, 4),
                                        "lower": lo,
                                        "upper": hi,
                                    },
                                )
                            )
                        # Velocity limit check via finite difference within episode
                        if (
                            i > 0
                            and vel_lim is not None
                            and vel_lim > 0.0
                            and recs[i - 1][vec_key] is not None
                            and d < len(recs[i - 1][vec_key])
                            and recs[i - 1][valid_key][d]
                            and recs[i]["ts"] is not None
                            and recs[i - 1]["ts"] is not None
                        ):
                            dt_s = (recs[i]["ts"] - recs[i - 1]["ts"]) / ts_scale
                            if dt_s > 1e-4:
                                dq_dt = abs(v - recs[i - 1][vec_key][d]) / dt_s
                                if dq_dt > vel_lim + 1e-3:
                                    vel_excess = dq_dt - vel_lim
                                    vel_breach_count += 1
                                    breach_eps.add(ep_id)
                                    add_reason(ep_id, "urdf_joint_limit_violation")
                                    if vel_excess > worst_excess and breach_count == 0:
                                        worst_excess = vel_excess
                                        worst_joint = jname
                                    breach_candidates.append(
                                        (
                                            vel_excess,
                                            {
                                                "episode_index": ep_id,
                                                "frame_index": r["fi"] if r["fi"] is not None else r["row_idx"],
                                                "source": source_name,
                                                "joint": jname,
                                                "kind": "velocity",
                                                "value": _round_hu(dq_dt, 4),
                                                "limit": vel_lim,
                                            },
                                        )
                                    )

        if breach_count > 0 or vel_breach_count > 0:
            breach_candidates.sort(key=lambda pair: -pair[0])
            top_examples = [item for _, item in breach_candidates[:10]]
            add_finding(
                "LR06",
                "ERROR",
                "URDF Joint Limit Violation",
                f"{breach_count} position and {vel_breach_count} velocity violation(s) exceed "
                f"{urdf_artifact.get('file_name', 'URDF')} limits across {len(breach_eps)} episode(s); "
                f"worst joint '{worst_joint}'.",
                metrics={
                    "subtype": "urdf_joint_limit_violation",
                    "violation_count": breach_count,
                    "velocity_violation_count": vel_breach_count,
                    "worst_joint": worst_joint,
                    "worst_excess": _round_hu(worst_excess, 4),
                    "episode_indices": sorted(breach_eps)[:20],
                },
                examples=top_examples,
            )

    # --- LR07: Dimension-normalized near-duplicate & genuine temporal pick-order bias (WARN only) ---
    dup_truncated = False
    if len(ep_action_groups) >= 4 and base_action_dim > 0:
        gripper_set = set(detected_gripper_dims)
        cont_dims = [d for d in range(base_action_dim) if d not in gripper_set] or list(range(base_action_dim))
        resampled: list[tuple[int, list[list[float]], float]] = []
        for ep_id, recs in sorted(ep_action_groups.items()):
            # Exclude episodes with any NaN in continuous dims so placeholders never look "duplicate"
            if any(not recs[k]["valid_a"][d] for k in range(len(recs)) for d in cont_dims):
                continue
            traj = [[r["action"][d] for d in cont_dims] for r in recs]
            rs_traj = _resample_trajectory(traj, 16)
            mean_norm = sum(math.hypot(*pt) for pt in rs_traj) / 16.0
            resampled.append((ep_id, rs_traj, mean_norm))

        norm_div = math.sqrt(len(cont_dims))
        dup_tol = 0.02
        dup_pairs: list[dict[str, Any]] = []
        pair_checks = 0
        repeated_trajectory = False
        resampled.sort(key=lambda item: item[2])
        for i in range(len(resampled)):
            ep_a, ta, norm_a = resampled[i]
            for j in range(i + 1, len(resampled)):
                ep_b, tb, norm_b = resampled[j]
                if (norm_b - norm_a) / norm_div >= dup_tol:
                    break
                pair_checks += 1
                if pair_checks > _MAX_PAIR_CHECKS:
                    dup_truncated = True
                    break
                dist_sum = sum(
                    math.hypot(*[(ta[k][d] - tb[k][d]) for d in range(len(cont_dims))])
                    for k in range(16)
                )
                mean_dist = (dist_sum / 16.0) / norm_div
                if mean_dist < dup_tol:
                    repeated_trajectory |= mean_dist < 1e-6
                    dup_pairs.append({"ep_a": ep_a, "ep_b": ep_b, "mean_l2": _round_hu(mean_dist, 4)})
            if dup_truncated:
                break

        # Genuine pick-order bias: strong correlation between episode index & final/mid pose (NOT home pose!)
        temporal_bias = False
        max_order_corr = 0.0
        if len(resampled) >= 6:
            by_ep = sorted(resampled, key=lambda item: item[0])
            ep_xs = [float(item[0]) for item in by_ep]
            for d in range(len(cont_dims)):
                end_ys = [item[1][-1][d] for item in by_ep]
                r_end = _pearson_corr(ep_xs, end_ys)
                if r_end is not None and abs(r_end) > max_order_corr:
                    max_order_corr = abs(r_end)
            if max_order_corr > 0.75:
                temporal_bias = True

        if dup_pairs or temporal_bias:
            parts: list[str] = []
            if dup_pairs:
                parts.append(f"{len(dup_pairs)} near-duplicate episode pair(s) (normalized L2 < {dup_tol})")
            if temporal_bias:
                parts.append(f"strong episode-order target pose correlation (|r|={_round_hu(max_order_corr, 3)} > 0.75)")
            add_finding(
                "LR07",
                "WARN" if repeated_trajectory else "INFO",
                "Nearly identical sampled trajectories" if repeated_trajectory else "Trajectory similarity or ordering",
                "Detected " + " and ".join(parts) + ".",
                metrics={
                    "subtype": "pick_order_or_start_bias" if temporal_bias else "near_duplicate_episode",
                    "near_duplicate_pair_count": len(dup_pairs),
                    "max_order_corr": _round_hu(max_order_corr, 3),
                    "dup_scan_truncated": dup_truncated,
                },
                examples=dup_pairs[:10],
            )
        if dup_truncated:
            add_finding(
                "LR07", "WARN", "Duplicate search incomplete",
                f"Reached {_MAX_PAIR_CHECKS} candidate pairs. Unchecked pairs may contain duplicates.",
                metrics={"subtype": "duplicate_search_limit", "checked_pairs": _MAX_PAIR_CHECKS},
            )

    # --- LR08: Video quality (black/EOF freeze/decode errors) & multi-camera sync ---
    luma_thr = 0.02 if (len(luma_events) >= 2 and 0.0 < max_luma_seen <= 1.0) else 5.0
    luma_black_examples: list[dict[str, Any]] = []
    for ep_id, fi_val, luma, bf_flag in luma_events:
        if bf_flag or (luma is not None and luma < luma_thr):
            luma_black_examples.append(
                {
                    "episode_index": ep_id,
                    "frame_index": fi_val,
                    "luma_mean": _round_hu(luma, 3) if luma is not None else None,
                    "black_frame": bf_flag,
                }
            )
    if luma_black_examples or cam_skew_examples:
        add_finding(
            "LR08",
            "ERROR" if luma_black_examples else "WARN",
            "Telemetry Video / Camera Sync Issue",
            f"Found {len(luma_black_examples)} black frame(s) and {len(cam_skew_examples)} camera sync skew "
            "event(s) (>100 ms) in telemetry metadata.",
            metrics={"black_frame_count": len(luma_black_examples), "camera_skew_count": len(cam_skew_examples)},
            examples=(luma_black_examples + cam_skew_examples)[:10],
        )

    video_check_status = "CHECKED_TELEMETRY_ONLY" if saw_telemetry_video_fields else "NO_VIDEOS_FOUND"
    if dataset_dir and not check_video and not saw_telemetry_video_fields:
        video_check_status = "SKIPPED_BY_REQUEST"
    video_files_scanned = 0
    video_files_total = 0
    video_files_truncated = False
    video_examples: list[dict[str, Any]] = []

    if dataset_dir is not None and check_video and dataset_dir.is_dir():
        vfiles, video_files_total, video_files_truncated = _collect_video_files(
            dataset_dir, follow_symlinks=follow_symlinks
        )
        if vfiles:
            ffprobe_bin = shutil.which("ffprobe")
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffprobe_bin or not ffmpeg_bin:
                video_check_status = "SKIPPED_NO_FFMPEG"
                add_finding(
                    "LR08",
                    "WARN",
                    "Video Inspection Skipped (ffmpeg Missing)",
                    f"Found {video_files_total} video file(s) under dataset directory, but ffprobe/ffmpeg are not "
                    "installed on PATH; black/freeze/sync checks were skipped.",
                    metrics={"video_file_count": video_files_total, "video_check_status": video_check_status},
                )
            else:
                video_check_status = "CHECKED_FFMPEG"
                scan_start = time.monotonic()
                durations_by_ep: dict[int, dict[str, float]] = defaultdict(dict)
                for vf in vfiles:
                    if (time.monotonic() - scan_start) > _MAX_VIDEO_SCAN_WALL_S:
                        video_check_status = "PARTIAL_TIMEOUT"
                        video_examples.append(
                            {"file": vf.name, "kind": "video_scan_budget_exceeded", "scanned": video_files_scanned, "total": video_files_total}
                        )
                        break
                    video_files_scanned += 1
                    spans = layout.videos.get(vf, [])
                    ep_from_name = None if spans else _parse_episode_from_video_name(vf)
                    cam_key = _parse_camera_key(vf, dataset_dir.resolve())
                    vid_dur_s: float | None = None
                    try:
                        pr_rc, pr_out, pr_err = _run_subprocess_bounded(
                            [
                                ffprobe_bin,
                                "-v",
                                "error",
                                "-protocol_whitelist",
                                "file",
                                "-select_streams",
                                "v:0",
                                "-count_packets",
                                "-show_entries",
                                "stream=nb_read_packets,duration,r_frame_rate",
                                "-of",
                                "json",
                                str(vf),
                            ],
                            timeout_s=10.0,
                        )
                        if pr_rc != 0:
                            video_examples.append(
                                {"file": vf.name, "episode_index": ep_from_name, "kind": "video_decode_error", "stage": "ffprobe", "exit_code": pr_rc}
                            )
                            if ep_from_name is not None:
                                add_reason(ep_from_name, "video_quality_issue")
                        elif pr_out.strip():
                            probe = json.loads(pr_out)
                            streams = probe.get("streams") or []
                            if streams:
                                st = streams[0]
                                dur_raw = st.get("duration")
                                if dur_raw is not None:
                                    try:
                                        dur_f = float(dur_raw)
                                        if math.isfinite(dur_f) and dur_f >= 0.0:
                                            vid_dur_s = dur_f
                                            if ep_from_name is not None:
                                                durations_by_ep[ep_from_name][cam_key] = dur_f
                                            elif spans:
                                                slack = 2.0 / declared_fps if declared_fps and declared_fps > 0 else 0.10
                                                missing = [ep for ep, _, end in spans if end > dur_f + slack]
                                                if missing:
                                                    video_examples.append({
                                                        "file": vf.name, "camera": cam_key,
                                                        "kind": "video_interval_past_eof",
                                                        "episode_indices": missing[:20],
                                                        "duration_s": dur_f,
                                                    })
                                                    for ep in missing:
                                                        add_reason(ep, "video_quality_issue")
                                    except ValueError:
                                        pass
                                rf_hz = _parse_r_frame_rate(st.get("r_frame_rate"))
                                if rf_hz is not None and declared_fps is not None and declared_fps > 0:
                                    if abs(rf_hz - declared_fps) / declared_fps * 100.0 > fps_tolerance_pct:
                                        video_examples.append(
                                            {"file": vf.name, "episode_index": ep_from_name, "kind": "video_fps_mismatch", "video_fps": _round_hu(rf_hz, 2), "declared_fps": _round_hu(declared_fps, 2)}
                                        )
                                nb_raw = st.get("nb_read_packets")
                                if nb_raw is not None and ep_from_name is not None and ep_from_name in ep_groups:
                                    try:
                                        nb_frames = int(nb_raw)
                                        pq_frames = len(ep_groups[ep_from_name])
                                        if abs(nb_frames - pq_frames) > 2:
                                            video_examples.append(
                                                {"file": vf.name, "episode_index": ep_from_name, "kind": "frame_count_mismatch", "video_frames": nb_frames, "parquet_frames": pq_frames}
                                            )
                                            add_reason(ep_from_name, "video_quality_issue")
                                    except ValueError:
                                        pass
                    except subprocess.TimeoutExpired:
                        video_examples.append({"file": vf.name, "episode_index": ep_from_name, "kind": "video_probe_timeout", "stage": "ffprobe"})
                    except (OSError, json.JSONDecodeError, ValueError):
                        video_examples.append({"file": vf.name, "episode_index": ep_from_name, "kind": "video_decode_error", "stage": "ffprobe"})

                    try:
                        fr_rc, _fr_out, stderr = _run_subprocess_bounded(
                            [
                                ffmpeg_bin,
                                "-nostdin",
                                "-v",
                                "info",
                                "-protocol_whitelist",
                                "file",
                                "-i",
                                str(vf),
                                "-vf",
                                "blackdetect=d=0.05:pix_th=0.05,freezedetect=n=0.003:d=0.5",
                                "-f",
                                "null",
                                "-",
                            ],
                            timeout_s=15.0,
                        )
                        if fr_rc != 0:
                            video_examples.append(
                                {"file": vf.name, "episode_index": ep_from_name, "kind": "video_decode_error", "stage": "ffmpeg", "exit_code": fr_rc}
                            )
                            if ep_from_name is not None:
                                add_reason(ep_from_name, "video_quality_issue")
                        black_hits = _BLACK_START_RE.findall(stderr)
                        if black_hits:
                            windows = [(float(start), float(stop)) for start, stop, _ in black_hits]
                            affected = _affected_episodes(spans, windows, ep_from_name)
                            video_examples.append(
                                {"file": vf.name, "camera": cam_key, "episode_index": ep_from_name,
                                 "episode_indices": affected[:20], "kind": "black_video_segment",
                                 "segments": len(windows), "intervals_s": windows[:10],
                                 "total_duration_s": _round_hu(sum(b-a for a,b in windows), 3)}
                            )
                            for episode in affected:
                                add_reason(episode, "video_quality_issue")
                        freeze_starts: list[float] = []
                        for s_raw in _FREEZE_START_RE.findall(stderr):
                            try:
                                fv = float(s_raw)
                                if math.isfinite(fv):
                                    freeze_starts.append(fv)
                            except ValueError:
                                pass
                        freeze_durs: list[float] = []
                        for d_raw in _FREEZE_DUR_RE.findall(stderr):
                            try:
                                fv = float(d_raw)
                                if math.isfinite(fv):
                                    freeze_durs.append(fv)
                            except ValueError:
                                pass
                        # Catch freezes continuing all the way to EOF (no freeze_duration line emitted!)
                        if len(freeze_starts) > len(freeze_durs):
                            unclosed = freeze_starts[-1]
                            eof_dur = max(0.0, (vid_dur_s - unclosed)) if vid_dur_s is not None else 0.5
                            freeze_durs.append(eof_dur)
                        if freeze_durs:
                            windows = [(start, start + duration) for start, duration in zip(freeze_starts, freeze_durs)]
                            affected = _affected_episodes(spans, windows, ep_from_name)
                            video_examples.append(
                                {"file": vf.name, "camera": cam_key, "episode_index": ep_from_name,
                                 "episode_indices": affected[:20], "kind": "frozen_video_segment",
                                 "segments": len(freeze_durs), "intervals_s": windows[:10],
                                 "total_duration_s": _round_hu(sum(freeze_durs), 3)}
                            )
                            for episode in affected:
                                add_reason(episode, "video_quality_issue")
                    except subprocess.TimeoutExpired:
                        video_examples.append({"file": vf.name, "episode_index": ep_from_name, "kind": "video_probe_timeout", "stage": "ffmpeg"})
                    except OSError:
                        video_examples.append({"file": vf.name, "episode_index": ep_from_name, "kind": "video_decode_error", "stage": "ffmpeg"})

                for ep_id, cam_durs in sorted(durations_by_ep.items()):
                    if len(cam_durs) >= 2:
                        drift = max(cam_durs.values()) - min(cam_durs.values())
                        if drift > 0.10:
                            video_examples.append(
                                {
                                    "episode_index": ep_id,
                                    "kind": "camera_duration_drift",
                                    "drift_s": _round_hu(drift, 3),
                                    "cameras": {k: _round_hu(v, 3) for k, v in sorted(cam_durs.items())},
                                }
                            )
                            add_reason(ep_id, "video_quality_issue")

                if video_files_truncated:
                    add_finding(
                        "LR08",
                        "WARN",
                        "Video Scan Truncated",
                        f"Scanned {video_files_scanned}/{video_files_total} video file(s) using camera-balanced round-robin.",
                        metrics={"video_files_scanned": video_files_scanned, "video_files_total": video_files_total, "video_files_truncated": True},
                    )
                if video_examples:
                    has_err = any(
                        e["kind"] in ("black_video_segment", "frame_count_mismatch", "video_decode_error", "video_fps_mismatch", "video_interval_past_eof")
                        for e in video_examples
                    )
                    add_finding(
                        "LR08",
                        "ERROR" if has_err else "WARN",
                        "Video Quality or Sync Issue",
                        f"Scanned {video_files_scanned}/{video_files_total} video file(s) with ffmpeg/ffprobe and found "
                        f"{len(video_examples)} issue(s).",
                        metrics={
                            "video_files_scanned": video_files_scanned,
                            "video_files_total": video_files_total,
                            "video_files_truncated": video_files_truncated,
                            "video_check_status": video_check_status,
                        },
                        examples=video_examples,
                    )

    if source_coverage is not None:
        # Preserve the originating file and row when several episodes share a shard.
        from bisect import bisect_right
        from itertools import accumulate
        files = source_coverage["files"]
        ends = list(accumulate(f["loaded_rows"] for f in files))
        for finding in findings:
            for example in finding["examples"]:
                row = example.get("row_index")
                if row is not None and ends and 0 <= row < ends[-1]:
                    file_id = bisect_right(ends, row)
                    example["file"] = files[file_id]["file"]
                    example["row_in_file"] = row - (ends[file_id - 1] if file_id else 0)
    error_count = sum(1 for f in findings if f["severity"] == "ERROR")
    warn_count = sum(1 for f in findings if f["severity"] == "WARN")
    incomplete = (
        layout.status == "INCOMPLETE" or video_files_truncated or dup_truncated
        or video_check_status in {"SKIPPED_NO_FFMPEG", "PARTIAL_TIMEOUT"}
        or any(e["kind"] in ("video_probe_timeout", "video_decode_error") for e in video_examples)
    )
    verdict = "FAIL" if error_count > 0 else (
        "INCOMPLETE" if incomplete else "WARN" if warn_count > 0 else "PASS"
    )

    digest_payload = {
        "schemaVersion": "wf-lerobot-checks-v2",
        "verdict": verdict,
        "errorCount": error_count,
        "warnCount": warn_count,
        "declaredFps": _round_hu(declared_fps, 3) if declared_fps is not None else None,
        "measuredHz": _round_hu(measured_hz, 3) if measured_hz is not None else None,
        "detectedGripperDims": detected_gripper_dims,
        "actionSpace": detected_action_space,
        "findingSummaries": [
            {"code": f["code"], "severity": f["severity"], "subtype": f["metrics"].get("subtype")}
            for f in sorted(findings, key=lambda x: (x["code"], x["severity"], str(x["metrics"].get("subtype") or "")))
        ],
        "videoCheckStatus": video_check_status,
        "videoFilesScanned": video_files_scanned,
        "videoFilesTotal": video_files_total,
        "quarantineExtras": {str(k): sorted(v) for k, v in sorted(extra_quarantine_reasons.items())},
    }
    if layout.status != "NOT_APPLICABLE":
        digest_payload["episodeLayout"] = layout.to_dict()
    checks_sha256 = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return {
        "schemaVersion": "wf-lerobot-checks-v2",
        "verdict": verdict,
        "passed": error_count == 0 and not incomplete,
        "incomplete": incomplete,
        "episode_layout": layout.to_dict(),
        "episode_statistics": episode_statistics,
        "error_count": error_count,
        "warn_count": warn_count,
        "info_count": sum(f["severity"] == "INFO" for f in findings),
        "detected_gripper_dims": detected_gripper_dims,
        "action_space": detected_action_space,
        "velocity_command_dims": velocity_dims,
        "declared_fps": _round_hu(declared_fps, 3) if declared_fps is not None else None,
        "measured_hz": _round_hu(measured_hz, 3) if measured_hz is not None else None,
        "video_check_status": video_check_status,
        "video_files_scanned": video_files_scanned,
        "video_files_total": video_files_total,
        "video_files_truncated": video_files_truncated,
        "findings": findings,
        "extra_quarantine_reasons": {int(k): sorted(v) for k, v in sorted(extra_quarantine_reasons.items())},
        "checks_sha256": checks_sha256,
    }
