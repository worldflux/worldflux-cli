"""Runtime, headless-sim & teleop silent-failure auditor (RT00-RT05).

Pure-stdlib deterministic diagnostics targeting field-validated failure modes that bypass
simple threshold checks and NaN/Inf guards:
- RT00: Fail-closed container decode integrity (undecoded messages / corrupt lines / stripped NaNs)
- RT01: Downstream firmware clamping masking upstream commands & actuator tracking drift
- RT02: Stale-feedback triage (sensor driver stall vs DDS/transport drop vs backpressure) & jump
- RT03: Physically invalid yet numerically stable headless-sim states (zero NaN/Inf)
- RT04: Teleop fault-alert corroboration & false-alert SNR triage
- RT05: Subsystem vs whole-system log divergence window localization (O((N+M) log M))
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

from .mcap_parser import McapChannelTiming


_RT_ISFINITE = math.isfinite
_SAFE_INT_BOUND = 10**308
_TIME_KEYS = ("log_time_ns", "timestamp_ns", "log_time", "timestamp", "ts", "time")
_VECTOR_KEYS = ("action", "requested_action", "executed_action", "observation.state", "joint_positions")
# Pure trajectory rows have no pose, scalar velocity, energy or contact signals.
# Any additional field takes the full extraction path.
_TRAJECTORY_FIELDS = frozenset((*_TIME_KEYS, *_VECTOR_KEYS, "episode_index", "frame_index", "seq"))


def _is_finite_num(val: Any) -> bool:
    if val is None:
        return False
    tv = type(val)
    if tv is float:
        return _RT_ISFINITE(val)
    if tv is int:
        return -_SAFE_INT_BOUND < val < _SAFE_INT_BOUND or _try_isfinite(val)
    if tv is bool or not isinstance(val, (int, float)):
        return False
    return _try_isfinite(val)


def _try_isfinite(val: Any) -> bool:
    try:
        return _RT_ISFINITE(val)
    except OverflowError:
        return False


def _opt_num(*vals: Any) -> float | None:
    for v in vals:
        if v is None:
            continue
        tv = type(v)
        if tv is float:
            if _RT_ISFINITE(v):
                return v
        elif tv is int:
            if -_SAFE_INT_BOUND < v < _SAFE_INT_BOUND or _try_isfinite(v):
                return float(v)
        elif _is_finite_num(v):
            return float(v)
    return None


def _parse_strict_bool(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if _is_finite_num(val):
        return val != 0
    if isinstance(val, str):
        low = val.strip().lower()
        return low in ("true", "1", "yes", "on")
    return False


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _round_hu(value: float, ndigits: int = 4) -> float:
    if not math.isfinite(value):
        return 0.0
    if abs(value) >= 1e20:
        out = round(float(value), max(0, ndigits))
        return 0.0 if out == 0.0 else out
    quant = Decimal("1") if ndigits <= 0 else Decimal("1." + ("0" * ndigits))
    out = float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))
    return 0.0 if out == 0.0 else out


def _nearest_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.floor(q * (len(s) - 1)))))
    return s[idx]


def _extract_episode(fr: dict[str, Any]) -> int:
    ep = fr.get("episode_index")
    if _is_finite_num(ep):
        return int(ep)
    return 0


def _extract_timestamp(fr: dict[str, Any]) -> float | None:
    ns = _opt_num(fr.get("log_time_ns"), fr.get("timestamp_ns"))
    if ns is not None:
        return ns / 1e9
    return _opt_num(fr.get("log_time"), fr.get("timestamp"), fr.get("ts"), fr.get("time"))


def _extract_header_stamp_raw(fr: dict[str, Any]) -> float | None:
    for key in ("header_stamp", "sensor_timestamp"):
        raw = fr.get(key)
        if _is_finite_num(raw):
            return float(raw)
        if isinstance(raw, dict):
            sec = _opt_num(raw.get("sec"), raw.get("secs"))
            nsec = _opt_num(raw.get("nanosec"), raw.get("nsecs")) or 0.0
            if sec is not None:
                return sec + nsec / 1e9
    return None


def _detect_ts_scale(stamps: list[float | None]) -> float:
    valid = [s for s in stamps if s is not None and math.isfinite(s)]
    if not valid:
        return 1.0
    max_abs = max(abs(s) for s in valid)
    if max_abs > 1e16:
        return 1e9
    if max_abs > 1e13:
        return 1e6
    if max_abs > 1e11:
        return 1e3
    pos_dts = [valid[i] - valid[i - 1] for i in range(1, len(valid)) if valid[i] > valid[i - 1]]
    if pos_dts:
        med = statistics.median(pos_dts)
        if med >= 1e6:
            return 1e9
        if med >= 5e3:
            return 1e6
        if med >= 10.0:
            return 1e3
    return 1.0


def _extract_float_vec(raw: Any) -> list[float] | None:
    if not isinstance(raw, list) or not raw:
        return None
    if not all(_is_finite_num(x) for x in raw):
        return None
    return [float(x) for x in raw]


def _extract_quat(fr: dict[str, Any]) -> tuple[list[float] | None, float | None]:
    pose = _as_dict(fr.get("pose"))
    imu = _as_dict(fr.get("imu"))
    odom = _as_dict(fr.get("odom"))
    odom_pose = _as_dict(odom.get("pose"))
    odom_pose_inner = _as_dict(odom_pose.get("pose"))
    cov0 = _opt_num(
        fr.get("orientation_covariance_0"),
        imu.get("orientation_covariance_0"),
        pose.get("orientation_covariance_0"),
    )
    candidates = [
        fr.get("quaternion"),
        fr.get("orientation"),
        pose.get("orientation"),
        imu.get("orientation"),
        odom_pose_inner.get("orientation"),
    ]
    for cand in candidates:
        if isinstance(cand, list) and len(cand) == 4 and all(_is_finite_num(x) for x in cand):
            return [float(x) for x in cand], cov0
        if isinstance(cand, dict):
            qx, qy, qz, qw = cand.get("x"), cand.get("y"), cand.get("z"), cand.get("w")
            if all(_is_finite_num(v) for v in (qx, qy, qz, qw)):
                return [float(qx), float(qy), float(qz), float(qw)], cov0
    return None, cov0


def _extract_position(fr: dict[str, Any]) -> list[float] | None:
    pose = _as_dict(fr.get("pose"))
    odom = _as_dict(fr.get("odom"))
    nav = _as_dict(fr.get("navigation"))
    for cand in (fr.get("position"), pose.get("position"), odom.get("position")):
        if isinstance(cand, list) and len(cand) >= 2 and all(_is_finite_num(x) for x in cand[:3]):
            vals = [float(x) for x in cand[:3]]
            if len(vals) == 2:
                vals.append(0.0)
            return vals
        if isinstance(cand, dict):
            px, py = cand.get("x"), cand.get("y")
            pz = cand.get("z", 0.0)
            if _is_finite_num(px) and _is_finite_num(py) and _is_finite_num(pz):
                return [float(px), float(py), float(pz)]
    # Fallback for navigation.pose_x_m / pose_y_m emitted by clean_frames
    px_n = _opt_num(nav.get("pose_x_m"))
    py_n = _opt_num(nav.get("pose_y_m"))
    if px_n is not None and py_n is not None:
        return [px_n, py_n, _opt_num(nav.get("pose_z_m")) or 0.0]
    return None


def _extract_scalar_cmd_actual(fr: dict[str, Any]) -> tuple[float | None, float | None, bool]:
    """Return (cmd, actual, both_signed)."""
    nav = _as_dict(fr.get("navigation"))
    ctrl = _as_dict(fr.get("control"))
    cmd_lin_x = _opt_num(fr.get("commanded_linear_x"))
    act_lin_x = _opt_num(fr.get("actual_linear_x"))
    if cmd_lin_x is not None and act_lin_x is not None:
        return cmd_lin_x, act_lin_x, True
    cmd_raw = _opt_num(
        fr.get("commanded_speed_mps"),
        nav.get("commanded_speed_mps"),
        ctrl.get("commanded_speed_mps"),
    )
    cmd_signed = False
    if cmd_raw is None:
        raw_cv = fr.get("cmd_vel")
        if _is_finite_num(raw_cv):
            cmd_raw = float(raw_cv)
            cmd_signed = True
        elif isinstance(raw_cv, dict):
            lx = _opt_num(_as_dict(raw_cv.get("linear")).get("x"), raw_cv.get("x"))
            if lx is not None:
                cmd_raw = lx
                cmd_signed = True
    act_raw = _opt_num(
        fr.get("actual_speed_mps"),
        fr.get("ego_speed_mps"),
        nav.get("ego_speed_mps"),
        ctrl.get("actual_speed_mps"),
    )
    if act_raw is None:
        return None, None, False
    # If comparing signed cmd_vel against non-negative speed magnitude, compare magnitudes!
    if cmd_raw is not None and cmd_signed and act_raw >= 0.0 and cmd_raw < 0.0:
        return abs(cmd_raw), act_raw, False
    return cmd_raw, act_raw, not cmd_signed


def _extract_scalar_speed(fr: dict[str, Any]) -> float | None:
    nav = _as_dict(fr.get("navigation"))
    spd = _opt_num(
        fr.get("ego_speed_mps"),
        fr.get("actual_speed_mps"),
        fr.get("speed_mps"),
        nav.get("ego_speed_mps"),
    )
    if spd is not None:
        return spd
    vel = fr.get("velocity")
    if _is_finite_num(vel):
        return float(vel)
    if isinstance(vel, list) and vel and all(_is_finite_num(x) for x in vel[:3]):
        return math.hypot(*[float(x) for x in vel[:3]])
    return None


def _extract_clearance(fr: dict[str, Any]) -> float | None:
    nav = _as_dict(fr.get("navigation"))
    sens = _as_dict(fr.get("sensor_state"))
    vals = [
        v
        for v in (
            _opt_num(fr.get("min_clearance_m")),
            _opt_num(fr.get("nearest_human_dist_m")),
            _opt_num(nav.get("nearest_human_dist_m")),
            _opt_num(sens.get("min_clearance_m")),
        )
        if v is not None
    ]
    return min(vals) if vals else None


def _is_override_active(fr: dict[str, Any]) -> bool:
    interlock = _as_dict(fr.get("interlock"))
    return _parse_strict_bool(fr.get("safety_override_active")) or _parse_strict_bool(
        interlock.get("safety_override_active")
    )


def _detect_discrete_gripper_dims(frames: list[dict[str, Any]], key: str = "action") -> set[int]:
    vecs = [_extract_float_vec(fr.get(key)) for fr in frames]
    valid_vecs = [v for v in vecs if v is not None]
    if not valid_vecs:
        return set()
    base_dim = min(len(v) for v in valid_vecs)
    if base_dim < 6 or len(valid_vecs) < 4:
        return set()
    disc: set[int] = set()
    for d in range(base_dim):
        uniq = {round(v[d], 3) for v in valid_vecs}
        if 2 <= len(uniq) <= 3:
            disc.add(d)
    return disc if len(disc) < base_dim else set()


def _safe_joint_limits(urdf_artifact: dict[str, Any] | None) -> list[dict[str, Any]]:
    raw = (urdf_artifact or {}).get("joint_limits") if isinstance(urdf_artifact, dict) else None
    if not isinstance(raw, list):
        return []
    return [jl for jl in raw if isinstance(jl, dict)]


def _sanitize_code_str(raw: Any, max_len: int = 64) -> str:
    s = str(raw).replace("\r", " ").replace("\n", " ").strip()
    return (s[:max_len] if s else "alert")


def _detect_rt01_clamping(
    frames: list[dict[str, Any]],
    *,
    urdf_artifact: dict[str, Any] | None = None,
    clamp_eps: float = 0.15,
    flat_tol: float = 5e-3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Detect RT01 downstream firmware clamping masking upstream commands & tracking drift."""
    findings: list[dict[str, Any]] = []
    clamp_events: list[dict[str, Any]] = []
    clamp_tick_set: set[int] = set()
    all_errors: list[float] = []
    moving_ticks = 0

    joint_limits = _safe_joint_limits(urdf_artifact)

    # 1. Scalar cmd vs actual speed (episode-aware, E-stop aware, reverse-safe)
    scalar_pairs: list[tuple[int, int, float, float]] = []
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict) or _TRAJECTORY_FIELDS.issuperset(fr) or _is_override_active(fr):
            continue
        cmd, act, _ = _extract_scalar_cmd_actual(fr)
        if cmd is not None and act is not None:
            scalar_pairs.append((_extract_episode(fr), idx, cmd, act))

    def _flush_scalar(run: list[tuple[int, float, float]]) -> None:
        if len(run) >= 3:
            for t_idx, _, _ in run:
                clamp_tick_set.add(t_idx)
            clamp_events.append(
                {
                    "source": "scalar_speed",
                    "start_tick": run[0][0],
                    "end_tick": run[-1][0],
                    "ticks": len(run),
                    "max_abs_cmd": _round_hu(max(abs(x[1]) for x in run), 4),
                    "clamped_actual": _round_hu(run[-1][2], 4),
                }
            )

    if scalar_pairs:
        run_ticks: list[tuple[int, float, float]] = []
        prev_ep: int | None = None
        prev_act: float | None = None
        for pos, (ep, idx, cmd, act) in enumerate(scalar_pairs):
            if prev_ep is not None and ep != prev_ep:
                _flush_scalar(run_ticks)
                run_ticks = []
                prev_act = None
            err = abs(cmd - act)
            all_errors.append(err)
            if abs(cmd) > 0.05 or abs(act) > 0.05:
                moving_ticks += 1
            actual_flat = prev_act is not None and abs(act - prev_act) < flat_tol
            next_flat = (
                pos + 1 < len(scalar_pairs)
                and scalar_pairs[pos + 1][0] == ep
                and abs(scalar_pairs[pos + 1][3] - act) < flat_tol
            )
            if err > clamp_eps:
                if run_ticks and not actual_flat:
                    _flush_scalar(run_ticks)
                    run_ticks = [(idx, cmd, act)] if next_flat else []
                elif actual_flat or next_flat:
                    run_ticks.append((idx, cmd, act))
                else:
                    _flush_scalar(run_ticks)
                    run_ticks = []
            else:
                _flush_scalar(run_ticks)
                run_ticks = []
            prev_ep = ep
            prev_act = act
        _flush_scalar(run_ticks)

    # 2. Explicit requested_action vs executed_action OR action[t] vs observation.state[t+1] (same episode!)
    explicit_pairs: list[tuple[str, int, int, list[float], list[float]]] = []
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict) or "requested_action" not in fr or "executed_action" not in fr:
            continue
        if _is_override_active(fr):
            continue
        req = _extract_float_vec(fr.get("requested_action"))
        exe = _extract_float_vec(fr.get("executed_action"))
        if req is not None and exe is not None:
            explicit_pairs.append(("requested_vs_executed", _extract_episode(fr), idx, req, exe))

    vec_pairs: list[tuple[str, int, int, list[float], list[float]]] = []
    vec_key_for_grip = "requested_action" if explicit_pairs else "action"
    if explicit_pairs:
        vec_pairs = explicit_pairs
    else:
        for idx in range(len(frames) - 1):
            f0, f1 = frames[idx], frames[idx + 1]
            if not isinstance(f0, dict) or not isinstance(f1, dict):
                continue
            if "action" not in f0 or "observation.state" not in f1:
                continue
            if _is_override_active(f0) or _is_override_active(f1):
                continue
            ep0, ep1 = _extract_episode(f0), _extract_episode(f1)
            if ep0 != ep1:
                continue
            a_t = _extract_float_vec(f0.get("action"))
            s_next = _extract_float_vec(f1.get("observation.state"))
            if a_t is not None and s_next is not None:
                vec_pairs.append(("action_vs_next_state", ep0, idx, a_t, s_next))

    if vec_pairs:
        grip_dims = _detect_discrete_gripper_dims(frames, key=vec_key_for_grip)
        dim_n = min(min(len(c), len(a)) for _, _, _, c, a in vec_pairs)
        cont_dims = [d for d in range(dim_n) if d not in grip_dims] or list(range(dim_n))
        for d in cont_dims:
            run_v: list[tuple[str, int, float, float, bool]] = []

            def _flush_vec(run_buf: list[tuple[str, int, float, float, bool]], dim_idx: int) -> None:
                if len(run_buf) >= 3:
                    for _, t_idx, _, _, _ in run_buf:
                        clamp_tick_set.add(t_idx)
                    clamp_events.append(
                        {
                            "source": run_buf[0][0],
                            "dim": dim_idx,
                            "start_tick": run_buf[0][1],
                            "end_tick": run_buf[-1][1],
                            "ticks": len(run_buf),
                            "max_abs_cmd": _round_hu(max(abs(x[2]) for x in run_buf), 4),
                            "clamped_actual": _round_hu(run_buf[-1][3], 4),
                            "cmd_beyond_urdf_limit": any(x[4] for x in run_buf),
                        }
                    )

            prev_ep_v: int | None = None
            prev_a_v: float | None = None
            for pos, (src, ep, idx, cmd_v, act_v) in enumerate(vec_pairs):
                if prev_ep_v is not None and ep != prev_ep_v:
                    _flush_vec(run_v, d)
                    run_v = []
                    prev_a_v = None
                c_val, a_val = cmd_v[d], act_v[d]
                err = abs(c_val - a_val)
                all_errors.append(err)
                if d == cont_dims[0] and (abs(c_val) > 0.05 or abs(a_val) > 0.05):
                    moving_ticks += 1
                actual_flat = prev_a_v is not None and abs(a_val - prev_a_v) < flat_tol
                next_flat = (
                    pos + 1 < len(vec_pairs)
                    and vec_pairs[pos + 1][1] == ep
                    and abs(vec_pairs[pos + 1][4][d] - a_val) < flat_tol
                )
                cmd_beyond_urdf = False
                if d < len(joint_limits):
                    lo = _opt_num(joint_limits[d].get("lower"))
                    hi = _opt_num(joint_limits[d].get("upper"))
                    if lo is not None and c_val < lo - 1e-4 and abs(a_val - lo) <= 0.05:
                        cmd_beyond_urdf = True
                    elif hi is not None and c_val > hi + 1e-4 and abs(a_val - hi) <= 0.05:
                        cmd_beyond_urdf = True
                if err > clamp_eps:
                    if run_v and not actual_flat and not cmd_beyond_urdf:
                        _flush_vec(run_v, d)
                        run_v = [(src, idx, c_val, a_val, cmd_beyond_urdf)] if next_flat else []
                    elif cmd_beyond_urdf or actual_flat or next_flat:
                        run_v.append((src, idx, c_val, a_val, cmd_beyond_urdf))
                    else:
                        _flush_vec(run_v, d)
                        run_v = []
                else:
                    _flush_vec(run_v, d)
                    run_v = []
                prev_ep_v = ep
                prev_a_v = a_val
            _flush_vec(run_v, d)

    p95_err = _nearest_quantile(all_errors, 0.95)
    if clamp_events:
        findings.append(
            {
                "code": "RT01",
                "severity": "ERROR",
                "subtype": "DOWNSTREAM_CLAMP_MASKING",
                "title": "Downstream Firmware Clamp Masking Upstream Command",
                "detail": (
                    f"Detected {len(clamp_events)} sustained clamping window(s) across "
                    f"{len(clamp_tick_set)} tick(s) where commands diverged >{clamp_eps:.2f} from a pinned actual value."
                ),
                "metrics": {
                    "clamp_window_count": len(clamp_events),
                    "clamp_tick_count": len(clamp_tick_set),
                    "p95_tracking_error": _round_hu(p95_err, 4),
                },
                "examples": clamp_events[:10],
            }
        )
    elif moving_ticks >= 5 and p95_err > 0.25:
        findings.append(
            {
                "code": "RT01",
                "severity": "WARN",
                "subtype": "ACTUATOR_TRACKING_DRIFT",
                "title": "Actuator Lag / Tracking Drift",
                "detail": f"p95 |command - actual| tracking error is {_round_hu(p95_err, 4)} (>0.25) across {moving_ticks} moving ticks.",
                "metrics": {
                    "clamp_window_count": 0,
                    "clamp_tick_count": 0,
                    "p95_tracking_error": _round_hu(p95_err, 4),
                },
                "examples": [],
            }
        )

    return findings, {
        "clamp_tick_set": clamp_tick_set,
        "clamp_window_count": len(clamp_events),
        "p95_tracking_error": _round_hu(p95_err, 4),
    }


def _detect_rt02_stale_triage(
    frames: list[dict[str, Any]], *, mcap_frame_ranges: list[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Classify RT02 stale feedback causes: driver stall vs DDS drop vs backpressure vs non-monotonic."""
    findings: list[dict[str, Any]] = []
    valid_frames = [fr if isinstance(fr, dict) else {} for fr in frames]
    episodes = [_extract_episode(fr) for fr in valid_frames]
    stamps = [_extract_timestamp(fr) for fr in valid_frames]
    hdr_raws = [_extract_header_stamp_raw(fr) for fr in valid_frames]
    hdr_scale = _detect_ts_scale(hdr_raws)
    # Fused MCAP frames still support payload checks. Their adjacency does not
    # describe any one MCAP message stream or preserve record order.
    mcap_frames = bytearray(len(valid_frames))
    for start, end in mcap_frame_ranges or ():
        if not 0 <= start <= end <= len(valid_frames):
            raise ValueError("Invalid MCAP frame range")
        mcap_frames[start:end] = b"\x01" * (end - start)

    # Each episode may have a different sampling rate. Never estimate the
    # cadence of raw rows from another script, source, or fused MCAP stream.
    intervals: dict[int, list[float]] = defaultdict(list)
    steps: dict[int, list[int]] = defaultdict(list)
    step_by_tick: dict[int, int] = {}
    for i in range(1, len(valid_frames)):
        ep = episodes[i]
        if ep != episodes[i - 1] or mcap_frames[i] or mcap_frames[i - 1]:
            continue
        if stamps[i] is not None and stamps[i - 1] is not None and stamps[i] > stamps[i - 1]:
            intervals[ep].append(stamps[i] - stamps[i - 1])
        for key in ("seq", "frame_index"):
            previous, current = valid_frames[i - 1].get(key), valid_frames[i].get(key)
            if _integer_id(previous) and _integer_id(current):
                step = _sequence_step(int(previous), int(current))
                if step is not None:
                    steps[ep].append(step)
                    step_by_tick[i] = step
                break
    cadence = {ep: statistics.median(values) for ep, values in intervals.items()}
    # A consistently decimated counter is not evidence of missing packets.
    strides = {
        ep: values[0] for ep, values in steps.items() if len(values) >= 2 and min(values) == max(values)
    }
    time_only_ticks: list[int] = []
    counter_only_ticks: list[int] = []
    driver_stall_ticks: list[int] = []
    dds_drop_ticks: list[int] = []
    backpressure_ticks: list[int] = []
    non_mono_ticks: list[int] = []
    jump_events: list[dict[str, Any]] = []
    stale_tick_set: set[int] = set()

    # Step deltas (episode-aware)
    action_deltas: list[float] = []
    step_delta_by_tick: dict[int, float] = {}
    prev_cmd_vec: list[float] | None = None
    prev_cmd_scalar: float | None = None
    for idx, fr in enumerate(valid_frames):
        if idx > 0 and episodes[idx] != episodes[idx - 1]:
            prev_cmd_vec = None
            prev_cmd_scalar = None
        av = _extract_float_vec(fr.get("action"))
        if av is not None:
            if prev_cmd_vec is not None and len(av) == len(prev_cmd_vec):
                dl = math.dist(av, prev_cmd_vec)
                action_deltas.append(dl)
                step_delta_by_tick[idx] = dl
            prev_cmd_vec = av
        elif (cs := _extract_scalar_cmd_actual(fr)[0]) is not None:
            if prev_cmd_scalar is not None:
                dl = abs(cs - prev_cmd_scalar)
                action_deltas.append(dl)
                step_delta_by_tick[idx] = dl
            prev_cmd_scalar = cs
    med_delta = statistics.median(action_deltas) if action_deltas else 0.0
    jump_thr = max(3.0 * med_delta, 0.35)

    # Separate clock-only or counter-only observations from joint evidence.
    burst: list[int] | None = None
    for i in range(1, len(valid_frames)):
        if episodes[i] != episodes[i - 1] or mcap_frames[i] or mcap_frames[i - 1]:
            burst = None
            continue
        ep = episodes[i]
        dt = stamps[i] - stamps[i - 1] if stamps[i] is not None and stamps[i - 1] is not None else None
        typical = cadence.get(ep)
        clock_gap = dt is not None and typical is not None and dt > 2.5 * typical
        count_gap = step_by_tick.get(i, 0) > strides.get(ep, 1)
        cause = None
        if dt is not None and dt < 0:
            non_mono_ticks.append(i)
            stale_tick_set.add(i)
            cause = "NON_MONOTONIC_TIMESTAMP"
            burst = None
        elif clock_gap or count_gap:
            burst = []
            if clock_gap and count_gap:
                dds_drop_ticks.append(i)
                stale_tick_set.add(i)
                cause = "DDS_OR_TRANSPORT_DROP"
            elif clock_gap:
                time_only_ticks.append(i)
                cause = "RECORDED_TIME_GAP"
            else:
                counter_only_ticks.append(i)
                cause = "COUNTER_GAP"
        elif burst is not None and dt is not None and typical is not None and dt < 0.35 * typical:
            burst.append(i)
            if len(burst) == 2:
                backpressure_ticks.extend(burst)
            elif len(burst) > 2:
                backpressure_ticks.append(i)
        else:
            burst = None

        if cause is not None and i in step_delta_by_tick and step_delta_by_tick[i] > jump_thr:
            jump_events.append({
                "tick": i, "delta": _round_hu(step_delta_by_tick[i]), "threshold": _round_hu(jump_thr),
                "cause": cause,
            })

    for ticks, subtype, title in (
        (time_only_ticks, "RECORDED_TIME_GAP", "Recorded Timing Gap"),
        (counter_only_ticks, "COUNTER_GAP", "Recorded Counter Gap"),
    ):
        if ticks:
            findings.append({
                "code": "RT02", "severity": "WARN", "subtype": subtype, "title": title,
                "detail": f"{len(ticks)} uncorroborated interval(s). The source and cause are unknown.",
                "metrics": {"count": len(ticks), "ticks": ticks[:20]},
                "examples": [{"tick": t, "episode_index": episodes[t]} for t in ticks[:10]],
            })

    # Sensor driver stall: NO sticky latch! Requires active stall per tick.
    frozen_run_ticks: list[int] = []
    prev_hdr: float | None = None
    prev_state_sig: Any = None
    for idx, fr in enumerate(valid_frames):
        if idx > 0 and episodes[idx] != episodes[idx - 1]:
            if len(frozen_run_ticks) >= 4:
                driver_stall_ticks.extend(frozen_run_ticks)
                stale_tick_set.update(frozen_run_ticks)
            frozen_run_ticks = []
            prev_hdr = None
            prev_state_sig = None

        hdr = (hdr_raws[idx] / hdr_scale) if hdr_raws[idx] is not None else None
        state_obj = fr.get("observation.state")
        state_sig = tuple(state_obj) if isinstance(state_obj, list) and all(_is_finite_num(x) for x in state_obj) else (
            state_obj if _is_finite_num(state_obj) else None
        )

        log_normal = False
        if idx > 0 and episodes[idx] == episodes[idx - 1] and stamps[idx] is not None and stamps[idx - 1] is not None:
            dt = stamps[idx] - stamps[idx - 1]
            typical = cadence.get(episodes[idx])
            log_normal = dt > 0.0 and (typical is None or dt <= 1.5 * typical)

        hdr_frozen = hdr is not None and prev_hdr is not None and abs(hdr - prev_hdr) < 1e-9
        st_frozen = False
        if log_normal and state_sig is not None and state_sig == prev_state_sig:
            cmd_val = _extract_scalar_cmd_actual(fr)[0]
            st_frozen = (cmd_val is not None and abs(cmd_val) > 0.05) or step_delta_by_tick.get(idx, 0.0) > 1e-4

        if log_normal and (hdr_frozen or st_frozen):
            frozen_run_ticks.append(idx)
        else:
            if len(frozen_run_ticks) >= 4:
                driver_stall_ticks.extend(frozen_run_ticks)
                stale_tick_set.update(frozen_run_ticks)
                if idx in step_delta_by_tick and step_delta_by_tick[idx] > jump_thr:
                    jump_events.append(
                        {"tick": idx, "delta": _round_hu(step_delta_by_tick[idx], 4), "threshold": _round_hu(jump_thr, 4), "cause": "SENSOR_DRIVER_STALL"}
                    )
            frozen_run_ticks = []

        prev_hdr = hdr
        prev_state_sig = state_sig

    if len(frozen_run_ticks) >= 4:
        driver_stall_ticks.extend(frozen_run_ticks)
        stale_tick_set.update(frozen_run_ticks)

    if non_mono_ticks:
        findings.append(
            {
                "code": "RT02",
                "severity": "ERROR",
                "subtype": "NON_MONOTONIC_TIMESTAMP",
                "title": "Non-Monotonic Timestamp Regression",
                "detail": f"{len(non_mono_ticks)} tick(s) moved backward in time (dt < 0).",
                "metrics": {"count": len(non_mono_ticks), "ticks": non_mono_ticks[:20]},
                "examples": [{"tick": t} for t in non_mono_ticks[:10]],
            }
        )
    if driver_stall_ticks:
        findings.append(
            {
                "code": "RT02",
                "severity": "ERROR",
                "subtype": "SENSOR_DRIVER_STALL",
                "title": "Sensor Driver Stall (Advancing Log Time, Frozen Payload)",
                "detail": f"{len(driver_stall_ticks)} tick(s) had advancing log timestamps while sensor header_stamp/state stayed frozen (>=4 ticks).",
                "metrics": {"count": len(driver_stall_ticks), "ticks": driver_stall_ticks[:20]},
                "examples": [{"tick": t} for t in driver_stall_ticks[:10]],
            }
        )
    if dds_drop_ticks:
        findings.append(
            {
                "code": "RT02",
                "severity": "ERROR",
                "subtype": "DDS_OR_TRANSPORT_DROP",
                "title": "Timing Gap with Counter Discontinuity",
                "detail": f"{len(dds_drop_ticks)} interval(s) had both a timing gap and a counter skip. The cause is unknown.",
                "metrics": {"count": len(dds_drop_ticks), "ticks": dds_drop_ticks[:20]},
                "examples": [{"tick": t} for t in dds_drop_ticks[:10]],
            }
        )
    if backpressure_ticks:
        findings.append(
            {
                "code": "RT02",
                "severity": "WARN",
                "subtype": "SUBSCRIBER_BACKPRESSURE",
                "title": "Catch-up Burst After a Gap",
                "detail": f"{len(backpressure_ticks)} consecutive catch-up tick(s) were observed after a timing or counter gap.",
                "metrics": {"count": len(backpressure_ticks), "ticks": backpressure_ticks[:20]},
                "examples": [{"tick": t} for t in backpressure_ticks[:10]],
            }
        )
    if jump_events:
        findings.append(
            {
                "code": "RT02",
                "severity": "ERROR",
                "subtype": "STALE_FEEDBACK_JUMP",
                "title": "Stale-Feedback Recovery Jump",
                "detail": f"{len(jump_events)} command/action spike(s) occurred immediately after a stale or dropped feedback window.",
                "metrics": {"count": len(jump_events)},
                "examples": jump_events[:10],
            }
        )

    return findings, {
        "stale_tick_set": stale_tick_set,
        "driver_stall_count": len(driver_stall_ticks),
        "dds_drop_count": len(dds_drop_ticks),
        "recorded_time_gap_count": len(time_only_ticks),
        "counter_gap_count": len(counter_only_ticks),
        "backpressure_count": len(backpressure_ticks),
        "stale_jump_count": len(jump_events),
        "non_monotonic_count": len(non_mono_ticks),
    }


_COUNTER_MAX = 2**32 - 1
_NEIGHBORS = 3
_MAX_TIMING_EXAMPLES = 10


def _sequence_step(previous: int, current: int) -> int | None:
    if current > previous:
        return current - previous
    if previous >= _COUNTER_MAX - 1023 and current < 1024:
        return current + _COUNTER_MAX + 1 - previous
    return None


def _channel_timing(
    source: int, channel_id: int, channel: McapChannelTiming,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    stamps, publisher_stamps, numbers = channel.log_time_ns, channel.publish_time_ns, channel.sequence
    seen = len(stamps)
    intervals = [stamps[i + 1] - stamps[i] for i in range(seen - 1)]
    positive = [interval for interval in intervals if interval > 0]
    typical = statistics.median_low(positive) if positive else None
    regular_intervals = [
        typical is not None and 4 * typical <= 5 * interval <= 6 * typical
        for interval in intervals
    ]
    enough_samples = len(positive) >= 10
    regular = enough_samples and 10 * sum(regular_intervals) >= 9 * len(intervals)

    constant_counter = not seen or all(number == numbers[0] for number in numbers)
    steps = [] if constant_counter else [
        _sequence_step(numbers[i], numbers[i + 1]) for i in range(seen - 1)
    ]
    disordered = steps.count(None)
    jumps = sum(step is not None and step > 1 for step in steps)
    full_capture = seen == channel.total_messages
    if constant_counter:
        counter_status = "unavailable" if not seen or numbers[0] == 0 else "constant"
    else:
        counter_status = "ambiguous_order_or_multiplexing" if disordered else "incrementing"

    key = {"source_index": source, "channel_id": channel_id, "topic": channel.topic}
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    record_reversals = publish_reversals = gaps = correlated = missing_values = 0

    def remember(kind: str, edge: int, **fields: Any) -> None:
        if len(examples[kind]) < _MAX_TIMING_EXAMPLES:
            examples[kind].append({
                **key, "previous_message_index": edge, "message_index": edge + 1,
                "previous_log_time_ns": stamps[edge], "log_time_ns": stamps[edge + 1], **fields,
            })

    for edge, interval in enumerate(intervals):
        if interval < 0:
            record_reversals += 1
            remember("record_time_regression", edge, log_delta_ns=interval)
        left_pub, right_pub = publisher_stamps[edge], publisher_stamps[edge + 1]
        publish_reversal = (
            left_pub > right_pub
            and left_pub != stamps[edge]
            and right_pub != stamps[edge + 1]
        )
        if publish_reversal:
            publish_reversals += 1
            remember("publish_time_regression", edge, publish_delta_ns=right_pub - left_pub,
                     previous_publish_time_ns=left_pub, publish_time_ns=right_pub)

        if not regular or typical is None or 2 * interval <= 5 * typical:
            continue
        left = edge - _NEIGHBORS
        right = edge + _NEIGHBORS + 1
        if left < 0 or right > len(intervals):
            continue
        neighbors = regular_intervals[left:edge] + regular_intervals[edge + 1:right]
        if not all(neighbors):
            continue
        gaps += 1
        detail = {"log_delta_ns": interval, "estimated_period_ns": typical}
        step = steps[edge] if steps else None
        counter_neighbors = steps[left:edge] + steps[edge + 1:right]
        if (
            full_capture and not disordered and not publish_reversal
            and step is not None and step > 1 and all(neighbor == 1 for neighbor in counter_neighbors)
        ):
            expected_interval = step * typical
            if 100 * abs(interval - expected_interval) <= max(25 * typical, 15 * expected_interval):
                correlated += 1
                missing_values += step - 1
                remember("corroborated_gap", edge, **detail, missing_sequence_values_estimate=step - 1,
                         previous_sequence=numbers[edge], sequence=numbers[edge + 1])
                continue
        remember("log_gap_only", edge, **detail)

    return {
        **key,
        "messages_seen": channel.total_messages,
        "headers_analyzed": seen,
        "capture_complete": full_capture,
        "publisher_identity": "unspecified_by_mcap_message_header",
        "record_time_regressions": record_reversals,
        "publish_time_regressions": publish_reversals,
        "equal_record_times": intervals.count(0),
        "max_positive_record_interval_ns": max(positive, default=None),
        "timing_status": "regular_estimate" if regular else ("variable" if enough_samples else "insufficient_samples"),
        "estimated_period_ns": typical if regular else None,
        "record_gap_intervals": gaps,
        "counter_status": counter_status,
        "counter_order_discontinuities": disordered,
        "counter_jump_intervals": jumps,
        "corroborated_gap_intervals": correlated,
        "estimated_missing_sequence_values": missing_values if correlated else None,
    }, examples


def _audit_mcap_timing(sources: dict[int, dict[int, McapChannelTiming]]) -> tuple[dict, list[dict]]:
    channels = []
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source, streams in sorted(sources.items()):
        for channel_id, timing in sorted(streams.items()):
            channel, details = _channel_timing(source, channel_id, timing)
            channels.append(channel)
            for kind, records in details.items():
                available = _MAX_TIMING_EXAMPLES - len(examples[kind])
                examples[kind].extend(records[:available])

    totals = {
        kind: sum(channel[kind] or 0 for channel in channels)
        for kind in (
            "record_time_regressions", "publish_time_regressions", "record_gap_intervals",
            "counter_jump_intervals", "corroborated_gap_intervals", "estimated_missing_sequence_values",
        )
    }
    gap_only = totals["record_gap_intervals"] - totals["corroborated_gap_intervals"]
    findings = []
    descriptions = (
        ("record_time_regression", "MCAP_RECORD_TIME_REGRESSION", "WARN", totals["record_time_regressions"],
         "MCAP Record Timestamp Reversal", "Record times decreased in file order on the same channel."),
        ("publish_time_regression", "MCAP_PUBLISH_TIME_REGRESSION", "WARN", totals["publish_time_regressions"],
         "MCAP Publish Timestamp Reversal", "Publish times decreased where both were distinct from record times."),
        ("log_gap_only", "MCAP_RECORD_TIME_GAP", "WARN", gap_only,
         "MCAP Record-Time Gap", "An observed interval exceeded the estimated regular cadence without corroborating counter evidence."),
        ("corroborated_gap", "MCAP_CORROBORATED_SEQUENCE_GAP", "ERROR", totals["corroborated_gap_intervals"],
         "MCAP Timing Gap with Sequence Discontinuity", "Observed intervals and counter jumps agreed with the surrounding cadence. Counts estimate missing sequence values; the source and cause are unknown."),
    )
    for kind, subtype, severity, count, title, detail in descriptions:
        if count:
            metrics: dict[str, Any] = {"interval_count": count}
            if kind == "corroborated_gap":
                metrics["estimated_missing_sequence_values"] = totals["estimated_missing_sequence_values"]
            findings.append({
                "code": "RT02", "subtype": subtype, "severity": severity, "title": title,
                "detail": detail, "metrics": metrics, "examples": examples[kind],
            })
    partial = sum(not channel["capture_complete"] for channel in channels)
    if partial:
        findings.append({
            "code": "RT02", "subtype": "MCAP_TIMING_CAPTURE_TRUNCATED", "severity": "WARN",
            "title": "MCAP Timing Header Coverage Limited",
            "detail": "The timing header budget was reached. Affected channels have partial timing coverage.",
            "metrics": {"partial_channel_count": partial}, "examples": [],
        })
    return {"schemaVersion": "wf-mcap-timing-v1", "channels": channels, "totals": totals}, findings


def _detect_rt03_physical_invariants(
    frames: list[dict[str, Any]],
    *,
    urdf_artifact: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Detect RT03 physically invalid yet numerically stable (zero NaN/Inf) states."""
    findings: list[dict[str, Any]] = []
    valid_frames = [fr if isinstance(fr, dict) else {} for fr in frames]
    joint_limits = _safe_joint_limits(urdf_artifact)
    if not joint_limits and all(_TRAJECTORY_FIELDS.issuperset(fr) for fr in valid_frames):
        return findings, {"total_anomaly_count": 0, "anomaly_tick_set": set()}
    episodes = [_extract_episode(fr) for fr in valid_frames]
    stamps = [_extract_timestamp(fr) for fr in valid_frames]
    ts_scale = _detect_ts_scale(stamps)

    quat_hits: list[dict[str, Any]] = []
    zero_quat_hits: list[dict[str, Any]] = []
    teleport_hits: list[dict[str, Any]] = []
    pen_hits: list[dict[str, Any]] = []
    energy_hits: list[dict[str, Any]] = []
    vel_blowup_hits: list[dict[str, Any]] = []
    urdf_hits: list[dict[str, Any]] = []
    anomaly_ticks: set[int] = set()

    prev_pos: list[float] | None = None
    prev_ts: float | None = None
    prev_ke: float | None = None
    prev_joint_pos: dict[str, tuple[list[float], float]] = {}

    for idx, fr in enumerate(valid_frames):
        if idx > 0 and episodes[idx] != episodes[idx - 1]:
            prev_pos = None
            prev_ts = None
            prev_ke = None
            prev_joint_pos.clear()

        # 1. Quaternion unit-norm check (REP-145 orientation_covariance[0]==-1 exempts unset [0,0,0,0])
        q, cov0 = _extract_quat(fr)
        if q is not None:
            norm = math.hypot(*q)
            if norm < 1e-6:
                if cov0 is None or cov0 != -1.0:
                    zero_quat_hits.append({"tick": idx, "quat_norm": 0.0})
                    anomaly_ticks.add(idx)
            elif abs(norm - 1.0) > 0.02:
                quat_hits.append({"tick": idx, "quat_norm": _round_hu(norm, 4)})
                anomaly_ticks.add(idx)

        # 2. Finite linear/angular velocity solver blowup
        rep_speed = _extract_scalar_speed(fr)
        ang_z = _opt_num(fr.get("angular_z_rps"), _as_dict(fr.get("navigation")).get("angular_z_rps"))
        if rep_speed is not None and abs(rep_speed) > 50.0:
            vel_blowup_hits.append({"tick": idx, "ego_speed_mps": _round_hu(rep_speed, 3)})
            anomaly_ticks.add(idx)
        elif ang_z is not None and abs(ang_z) > 100.0:
            vel_blowup_hits.append({"tick": idx, "angular_z_rps": _round_hu(ang_z, 3)})
            anomaly_ticks.add(idx)

        # 3. Kinematic teleport (episode-aware; works even when rep_speed is absent!)
        pos = _extract_position(fr)
        ts = stamps[idx]
        if pos is not None and prev_pos is not None and ts is not None and prev_ts is not None and ts > prev_ts:
            dt_s = (ts - prev_ts) / ts_scale
            if dt_s > 1e-4:
                disp = math.hypot(pos[0] - prev_pos[0], pos[1] - prev_pos[1], pos[2] - prev_pos[2])
                implied_speed = disp / dt_s
                if rep_speed is not None and math.isfinite(rep_speed):
                    lim = max(abs(rep_speed) * 3.0, abs(rep_speed) + 0.5)
                    if implied_speed > lim and implied_speed > 0.5:
                        teleport_hits.append(
                            {
                                "tick": idx,
                                "implied_speed_mps": _round_hu(implied_speed, 3),
                                "reported_speed_mps": _round_hu(abs(rep_speed), 3),
                                "dt_s": _round_hu(dt_s, 4),
                            }
                        )
                        anomaly_ticks.add(idx)
                elif implied_speed > 25.0:
                    teleport_hits.append(
                        {"tick": idx, "implied_speed_mps": _round_hu(implied_speed, 3), "reported_speed_mps": None, "dt_s": _round_hu(dt_s, 4)}
                    )
                    anomaly_ticks.add(idx)
        if pos is not None:
            prev_pos = pos
            if ts is not None:
                prev_ts = ts

        # 4. Interpenetration / ground penetration
        pen_depth = _opt_num(fr.get("penetration_depth_m"), fr.get("contact_depth_m"))
        z_m = _opt_num(fr.get("z_m"))
        ground_z = _opt_num(fr.get("ground_z_m"))
        if pen_depth is not None and pen_depth > 0.01:
            pen_hits.append({"tick": idx, "penetration_depth_m": _round_hu(pen_depth, 4)})
            anomaly_ticks.add(idx)
        elif z_m is not None and ground_z is not None and z_m < ground_z - 0.02:
            pen_hits.append(
                {
                    "tick": idx,
                    "z_m": _round_hu(z_m, 4),
                    "ground_z_m": _round_hu(ground_z, 4),
                    "penetration_depth_m": _round_hu(ground_z - z_m, 4),
                }
            )
            anomaly_ticks.add(idx)

        # 5. Physically consistent kinetic energy injection (positive power/kg, never flags normal 500kg AMR or braking!)
        mass = _opt_num(fr.get("mass_kg"))
        ke = _opt_num(fr.get("kinetic_energy_j"))
        if ke is None and mass is not None and mass > 0 and rep_speed is not None:
            ke = 0.5 * mass * (rep_speed * rep_speed)
        if ke is not None:
            if prev_ke is not None and prev_ts is not None and ts is not None and ts > prev_ts:
                dt_s = max(1e-4, (ts - prev_ts) / ts_scale)
                d_ke = ke - prev_ke
                coll = _parse_strict_bool(_as_dict(fr.get("contacts")).get("collision")) or _parse_strict_bool(fr.get("collision"))
                if d_ke > 0.0 and not coll:
                    power_w = d_ke / dt_s
                    is_spike = (mass is not None and mass > 0 and (power_w / mass) > 100.0) or (
                        mass is None and d_ke > 50.0 and power_w > 500.0
                    )
                    if is_spike:
                        energy_hits.append(
                            {"tick": idx, "delta_ke_j": _round_hu(d_ke, 2), "power_w": _round_hu(power_w, 1)}
                        )
                        anomaly_ticks.add(idx)
            prev_ke = ke

        # 6. Finite URDF joint position, velocity & effort limits
        if joint_limits:
            for src_key in ("action", "observation.state", "joint_positions"):
                vec = _extract_float_vec(fr.get(src_key))
                if vec is None:
                    continue
                for d in range(min(len(vec), len(joint_limits))):
                    jl = joint_limits[d]
                    lo = _opt_num(jl.get("lower"))
                    hi = _opt_num(jl.get("upper"))
                    vel_lim = _opt_num(jl.get("velocity"))
                    val = vec[d]
                    jname = str(jl.get("name") or f"joint_{d}")
                    if (lo is not None and hi is not None and lo <= hi and (val < lo - 1e-4 or val > hi + 1e-4)):
                        urdf_hits.append({"tick": idx, "source": src_key, "joint": jname, "kind": "position", "value": _round_hu(val, 4), "lower": lo, "upper": hi})
                        anomaly_ticks.add(idx)
                    if src_key in prev_joint_pos and vel_lim is not None and vel_lim > 0.0 and ts is not None:
                        p_vec, p_ts = prev_joint_pos[src_key]
                        if d < len(p_vec) and ts > p_ts:
                            dt_s = (ts - p_ts) / ts_scale
                            if dt_s > 1e-4:
                                dq_dt = abs(val - p_vec[d]) / dt_s
                                if dq_dt > vel_lim + 1e-3:
                                    urdf_hits.append({"tick": idx, "source": src_key, "joint": jname, "kind": "velocity", "value": _round_hu(dq_dt, 4), "limit": vel_lim})
                                    anomaly_ticks.add(idx)
                if ts is not None:
                    prev_joint_pos[src_key] = (vec, ts)

            j_vels = _extract_float_vec(fr.get("joint_velocities"))
            if j_vels is not None:
                for d in range(min(len(j_vels), len(joint_limits))):
                    vel_lim = _opt_num(joint_limits[d].get("velocity"))
                    if vel_lim is not None and vel_lim > 0.0 and abs(j_vels[d]) > vel_lim + 1e-3:
                        urdf_hits.append({"tick": idx, "source": "joint_velocities", "joint": str(joint_limits[d].get("name") or f"joint_{d}"), "kind": "velocity", "value": _round_hu(abs(j_vels[d]), 4), "limit": vel_lim})
                        anomaly_ticks.add(idx)

            j_effs = _extract_float_vec(fr.get("joint_efforts"))
            if j_effs is not None:
                for d in range(min(len(j_effs), len(joint_limits))):
                    eff_lim = _opt_num(joint_limits[d].get("effort"))
                    if eff_lim is not None and eff_lim > 0.0 and abs(j_effs[d]) > eff_lim + 1e-3:
                        urdf_hits.append({"tick": idx, "source": "joint_efforts", "joint": str(joint_limits[d].get("name") or f"joint_{d}"), "kind": "effort", "value": _round_hu(abs(j_effs[d]), 4), "limit": eff_lim})
                        anomaly_ticks.add(idx)

    total_hits = len(quat_hits) + len(zero_quat_hits) + len(teleport_hits) + len(pen_hits) + len(energy_hits) + len(vel_blowup_hits) + len(urdf_hits)
    if total_hits > 0:
        has_error = bool(quat_hits or zero_quat_hits or teleport_hits or pen_hits or vel_blowup_hits or urdf_hits)
        parts: list[str] = []
        if quat_hits:
            parts.append(f"{len(quat_hits)} non-unit quaternion(s)")
        if zero_quat_hits:
            parts.append(f"{len(zero_quat_hits)} zero/uninitialized quaternion(s)")
        if teleport_hits:
            parts.append(f"{len(teleport_hits)} kinematic teleport(s)")
        if pen_hits:
            parts.append(f"{len(pen_hits)} penetration event(s)")
        if vel_blowup_hits:
            parts.append(f"{len(vel_blowup_hits)} velocity blowup(s)")
        if energy_hits:
            parts.append(f"{len(energy_hits)} kinetic energy spike(s)")
        if urdf_hits:
            parts.append(f"{len(urdf_hits)} URDF limit breach(es)")
        findings.append(
            {
                "code": "RT03",
                "severity": "ERROR" if has_error else "WARN",
                "subtype": "PHYSICALLY_INVALID_NUMERICALLY_STABLE",
                "title": "Physically Invalid Numerically Stable State",
                "detail": "Detected finite-valued physics anomalies (zero NaN/Inf): " + ", ".join(parts) + ".",
                "metrics": {
                    "non_unit_quaternion_count": len(quat_hits),
                    "zero_quaternion_count": len(zero_quat_hits),
                    "kinematic_teleport_count": len(teleport_hits),
                    "penetration_count": len(pen_hits),
                    "velocity_blowup_count": len(vel_blowup_hits),
                    "energy_spike_count": len(energy_hits),
                    "urdf_breach_count": len(urdf_hits),
                    "total_anomaly_count": total_hits,
                },
                "examples": (quat_hits + zero_quat_hits + teleport_hits + pen_hits + vel_blowup_hits + urdf_hits + energy_hits)[:10],
            }
        )
    return findings, {"total_anomaly_count": total_hits, "anomaly_tick_set": anomaly_ticks}


def detect_clamp_and_sim_signals(
    frames: list[dict[str, Any]],
    *,
    urdf_artifact: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Lightweight helper for mod_gate.detect_silent_failures() surfacing RT01/RT03 signals."""
    out: list[dict[str, Any]] = []
    rt01, info01 = _detect_rt01_clamping(frames, urdf_artifact=urdf_artifact)
    for f in rt01:
        if f.get("subtype") == "DOWNSTREAM_CLAMP_MASKING":
            out.append(
                {
                    "code": "DOWNSTREAM_CLAMP_MASKING",
                    "severity": "HIGH",
                    "count": len(info01["clamp_tick_set"]),
                    "detail": f["detail"],
                }
            )
    rt03, info03 = _detect_rt03_physical_invariants(frames, urdf_artifact=urdf_artifact)
    for f in rt03:
        out.append(
            {
                "code": "PHYSICALLY_INVALID_SIM_STATE",
                "severity": "HIGH" if f["severity"] == "ERROR" else "MEDIUM",
                "count": int(info03["total_anomaly_count"]),
                "detail": f["detail"],
            }
        )
    return out


def _detect_rt04_false_alerts(
    frames: list[dict[str, Any]],
    *,
    clamp_ticks: set[int],
    stale_ticks: set[int],
    anomaly_ticks: set[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Corroborate teleop safety/fault alerts against physical telemetry (±0.5 s or ±2 ticks) & compute SNR."""
    findings: list[dict[str, Any]] = []
    valid_frames = [fr if isinstance(fr, dict) else {} for fr in frames]
    alert_ticks: list[tuple[int, str]] = []
    for idx, fr in enumerate(valid_frames):
        if _TRAJECTORY_FIELDS.issuperset(fr):
            continue
        diag = _as_dict(fr.get("diagnostics"))
        safety = _as_dict(fr.get("safety"))
        raw_alerts = fr.get("alerts")
        if isinstance(raw_alerts, list):
            for item in raw_alerts:
                if isinstance(item, dict):
                    alert_ticks.append((idx, _sanitize_code_str(item.get("code") or item.get("name") or "alert")))
                else:
                    alert_ticks.append((idx, _sanitize_code_str(item)))
        active = (
            _parse_strict_bool(fr.get("fault_alert"))
            or _parse_strict_bool(fr.get("collision_warning"))
            or _parse_strict_bool(fr.get("safety_alert"))
            or _parse_strict_bool(fr.get("alert_active"))
            or _parse_strict_bool(diag.get("fault_alert"))
            or _parse_strict_bool(safety.get("fault_alert"))
        )
        if active:
            code = _sanitize_code_str(fr.get("alert_code") or safety.get("alert_code") or "safety_alert")
            alert_ticks.append((idx, code))

    if not alert_ticks:
        return findings, {
            "total_alerts": 0,
            "confirmed_faults": 0,
            "false_alerts": 0,
            "false_alert_rate_pct": 0.0,
            "signal_to_noise_ratio": None,
        }

    episodes = [_extract_episode(fr) for fr in valid_frames]
    stamps = [_extract_timestamp(fr) for fr in valid_frames]
    ts_scale = _detect_ts_scale(stamps)
    use_time_window = all(t is not None for t in stamps) and len(valid_frames) > 0

    physical_ticks: set[int] = set(clamp_ticks) | set(stale_ticks) | set(anomaly_ticks or ())
    prev_speed: float | None = None
    prev_ts_s: float | None = None
    for idx, fr in enumerate(valid_frames):
        if idx > 0 and episodes[idx] != episodes[idx - 1]:
            prev_speed = None
            prev_ts_s = None
        coll = _parse_strict_bool(_as_dict(fr.get("contacts")).get("collision")) or _parse_strict_bool(fr.get("collision"))
        clr = _extract_clearance(fr)
        jerk = _opt_num(fr.get("jerk"), _as_dict(fr.get("kinematics")).get("jerk_mps3"))
        spd = _extract_scalar_speed(fr)
        ts_s = (stamps[idx] / ts_scale) if stamps[idx] is not None else None
        if coll or (clr is not None and clr < 0.85) or (jerk is not None and abs(jerk) > 6.5):
            physical_ticks.add(idx)
        if spd is not None and prev_speed is not None:
            if ts_s is not None and prev_ts_s is not None and ts_s > prev_ts_s:
                if abs(spd - prev_speed) / (ts_s - prev_ts_s) > 8.0:
                    physical_ticks.add(idx)
            elif abs(spd - prev_speed) > 1.0:
                physical_ticks.add(idx)
        if spd is not None:
            prev_speed = spd
        if ts_s is not None:
            prev_ts_s = ts_s

    # Pre-index physical tick times per episode for O(log P) corroboration
    phys_times_by_ep: dict[int, list[float]] = defaultdict(list)
    if use_time_window:
        for p_idx in sorted(physical_ticks):
            phys_times_by_ep[episodes[p_idx]].append(stamps[p_idx] / ts_scale)
        for values in phys_times_by_ep.values():
            values.sort()

    confirmed_events: list[dict[str, Any]] = []
    uncorroborated_by_code: dict[str, list[int]] = defaultdict(list)
    for tick, code in alert_ticks:
        corroborated = False
        if use_time_window:
            ep = episodes[tick]
            ptimes = phys_times_by_ep.get(ep)
            if ptimes:
                at = stamps[tick] / ts_scale
                pos = bisect_left(ptimes, at)
                if (pos < len(ptimes) and abs(ptimes[pos] - at) <= 0.5) or (pos > 0 and abs(ptimes[pos - 1] - at) <= 0.5):
                    corroborated = True
        else:
            corroborated = any(
                j in physical_ticks and episodes[j] == episodes[tick] for j in range(tick - 2, tick + 3)
            )
        if corroborated:
            confirmed_events.append({"tick": tick, "code": code, "classification": "CONFIRMED_PHYSICAL_FAULT"})
        else:
            uncorroborated_by_code[code].append(tick)

    false_events: list[dict[str, Any]] = []
    for code, ticks in sorted(uncorroborated_by_code.items()):
        cls = "CHRONIC_NOISY_ALERT" if len(ticks) >= 3 else "SINGLE_TICK_GLITCH"
        for t in ticks:
            false_events.append({"tick": t, "code": code, "classification": cls})

    total = len(alert_ticks)
    confirmed_n = len(confirmed_events)
    false_n = len(false_events)
    false_rate = (100.0 * false_n / total) if total else 0.0
    snr: float | None = _round_hu(confirmed_n / false_n, 3) if false_n > 0 else None

    if false_rate >= 50.0 and (false_n >= 3 or (total >= 2 and confirmed_n == 0)):
        findings.append(
            {
                "code": "RT04",
                "severity": "WARN",
                "subtype": "TELEOP_FALSE_ALERT_TRIAGE",
                "title": "Teleop Alerts Without Physical Corroboration",
                "detail": (
                    f"{false_n}/{total} alert(s) ({_round_hu(false_rate, 1)}%) lacked physical corroboration "
                    f"(SNR={snr})."
                ),
                "metrics": {
                    "total_alerts": total,
                    "confirmed_faults": confirmed_n,
                    "false_alerts": false_n,
                    "false_alert_rate_pct": _round_hu(false_rate, 2),
                    "signal_to_noise_ratio": snr,
                },
                "examples": (confirmed_events + false_events)[:10],
            }
        )

    return findings, {
        "total_alerts": total,
        "confirmed_faults": confirmed_n,
        "false_alerts": false_n,
        "false_alert_rate_pct": _round_hu(false_rate, 2),
        "signal_to_noise_ratio": snr,
    }


def _extract_semantic_signals(fr: dict[str, Any]) -> dict[str, list[float]]:
    """Keep command, measured speed, signed linear velocity and joint state distinct."""
    out: dict[str, list[float]] = {}
    for key in _VECTOR_KEYS:
        raw_v = fr.get(key)
        if raw_v is not None:
            vector = _extract_float_vec(raw_v)
            if vector is not None:
                out[key] = vector
    if _TRAJECTORY_FIELDS.issuperset(fr):
        return out
    nav_raw = fr.get("navigation")
    ctrl_raw = fr.get("control")
    nav = nav_raw if type(nav_raw) is dict else {}
    ctrl = ctrl_raw if type(ctrl_raw) is dict else {}
    raw_cmd = fr.get("cmd_vel")
    cmd_spd = _opt_num(
        fr.get("commanded_speed_mps"),
        nav.get("commanded_speed_mps") if nav else None,
        ctrl.get("commanded_speed_mps") if ctrl else None,
    )
    if cmd_spd is not None:
        out["commanded_speed_mps"] = [cmd_spd]
    ego_spd = _opt_num(
        fr.get("actual_speed_mps"),
        fr.get("ego_speed_mps"),
        nav.get("ego_speed_mps") if nav else None,
        ctrl.get("actual_speed_mps") if ctrl else None,
        fr.get("speed_mps"),
    )
    if ego_spd is not None:
        out["ego_speed_mps"] = [ego_spd]
    if raw_cmd is not None or "commanded_linear_x" in fr:
        cmd_dict = raw_cmd if type(raw_cmd) is dict else {}
        lin = cmd_dict.get("linear") if cmd_dict else None
        cmd_lx = _opt_num(
            fr.get("commanded_linear_x"),
            raw_cmd,
            lin.get("x") if type(lin) is dict else None,
            cmd_dict.get("x") if cmd_dict else None,
        )
        if cmd_lx is not None:
            out["commanded_linear_x"] = [cmd_lx]
    act_lx = _opt_num(fr.get("actual_linear_x"))
    if act_lx is not None:
        out["actual_linear_x"] = [act_lx]
    return out


_ALIGNMENT_NS = 50_000_000


def _integer_id(value: Any) -> bool:
    return _is_finite_num(value) and int(value) == value


def _alignment_keys(
    rows: list[int], frames: list[dict[str, Any]], mode: str,
) -> list[tuple[int, int]]:
    if mode == "episode_order":
        return [(ordinal, row) for ordinal, row in enumerate(rows)]
    if mode != "timestamp":
        return [(int(frames[i][mode]), i) for i in rows if _integer_id(frames[i].get(mode))]

    scale = int(_detect_ts_scale([_extract_timestamp(frames[i]) for i in rows]))
    keys = []
    for i in rows:
        frame = frames[i]
        for key in _TIME_KEYS:
            value = frame.get(key)
            if not _is_finite_num(value):
                continue
            # Do not convert an integer nanosecond timestamp to a float first.
            multiplier = 1 if key.endswith("_ns") else 1_000_000_000 // scale
            ns = value * multiplier if isinstance(value, int) else round(Decimal(str(value)) * multiplier)
            keys.append((ns, i))
            break
    return keys


def _alignment_mode(
    whole: list[dict[str, Any]], subsystem: list[dict[str, Any]], left: list[int], right: list[int],
) -> str:
    def present(rows: list[int], frames: list[dict[str, Any]], keys: tuple[str, ...]) -> bool:
        return any(key in frames[i] for i in rows for key in keys)

    explicit = False
    for name, keys in (("timestamp", _TIME_KEYS), ("frame_index", ("frame_index",)), ("seq", ("seq",))):
        first, second = present(left, whole, keys), present(right, subsystem, keys)
        if first and second:
            return name
        explicit |= first or second
    return "incompatible_keys" if explicit else "episode_order"


def _detect_rt05_subsystem_diff(
    whole_frames: list[dict[str, Any]],
    subsystem_frames: list[dict[str, Any]],
    *,
    subsystem_name: str = "subsystem",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare all shared signals once per independently aligned pair."""
    from .runtime_alignment import ordered_pairs

    safe_name = Path(subsystem_name).name if subsystem_name else "subsystem"
    findings: list[dict[str, Any]] = []
    episodes: list[dict[int, list[int]]] = []
    invalid_ids = 0
    for frames in (whole_frames, subsystem_frames):
        groups: dict[int, list[int]] = defaultdict(list)
        for i, frame in enumerate(frames):
            if not isinstance(frame, dict):
                continue
            episode = frame.get("episode_index", 0)
            if _integer_id(episode):
                groups[int(episode)].append(i)
            else:
                invalid_ids += 1
        episodes.append(groups)

    methods: dict[str, int] = defaultdict(int)
    signal_counts: dict[str, int] = defaultdict(int)
    signal_peaks: dict[str, float] = {}
    mismatch_count = overflow_count = matched = 0
    unmatched_episodes = 0
    max_skew: int | None = None
    examples: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    peaks: list[tuple[float, int, int, int, str, int | None]] = []
    for episode in sorted(episodes[0].keys() | episodes[1].keys()):
        left, right = episodes[0].get(episode, []), episodes[1].get(episode, [])
        if not left or not right:
            unmatched_episodes += 1
            continue
        mode = _alignment_mode(whole_frames, subsystem_frames, left, right)
        if mode == "incompatible_keys":
            unmatched_episodes += 1
            continue
        a, b = _alignment_keys(left, whole_frames, mode), _alignment_keys(right, subsystem_frames, mode)
        invalid_ids += len(left) + len(right) - len(a) - len(b)
        pairs = ordered_pairs(a, b, _ALIGNMENT_NS if mode == "timestamp" else 0)
        methods[mode] += len(pairs)
        matched += len(pairs)
        aligned_before = len(peaks)
        for wi, si, skew in pairs:
            first = _extract_semantic_signals(whole_frames[wi])
            second = _extract_semantic_signals(subsystem_frames[si])
            deltas: dict[str, float] = {}
            for key, wv in first.items():
                sv = second.get(key)
                if sv is None:
                    continue
                if len(wv) != len(sv):
                    mismatch_count += 1
                    if len(mismatches) < 5:
                        mismatches.append({
                            "tick": wi, "subsystem_tick": si, "episode_index": episode, "signal": key,
                            "whole_dim": len(wv), "subsystem_dim": len(sv),
                        })
                    continue
                distance = math.dist(wv, sv)
                if not math.isfinite(distance):
                    overflow_count += 1
                    continue
                deltas[key] = distance
                signal_counts[key] += 1
                signal_peaks[key] = max(signal_peaks.get(key, 0.0), distance)
            if not deltas:
                continue
            skew_ns = skew if mode == "timestamp" else None
            if skew_ns is not None:
                max_skew = max(max_skew or 0, skew_ns)
            peak_key = max(deltas, key=deltas.get)
            peaks.append((deltas[peak_key], wi, si, episode, peak_key, skew_ns))
            if len(examples) < 5:
                examples.append({
                    "tick": wi, "subsystem_tick": si, "episode_index": episode, "skew_ns": skew_ns,
                    "method": mode, "deltas_l2": {key: _round_hu(v) for key, v in deltas.items()},
                })
        if aligned_before == len(peaks):
            unmatched_episodes += 1

    aligned = len(peaks)
    peak = max(peaks, key=lambda p: p[0]) if peaks else None
    p95 = _nearest_quantile([p[0] for p in peaks], 0.95) if peaks else None
    incomplete = bool(not aligned or mismatch_count or invalid_ids or overflow_count)
    partial = aligned < max(len(whole_frames), len(subsystem_frames))
    info = {
        "status": "INCOMPLETE" if incomplete else "PARTIAL" if partial else "COMPLETE",
        "whole_ticks": len(whole_frames), "subsystem_ticks": len(subsystem_frames),
        "matched_ticks": matched, "aligned_ticks": aligned, "distinct_aligned_samples": aligned,
        "uncompared_whole_ticks": len(whole_frames) - aligned,
        "uncompared_subsystem_ticks": len(subsystem_frames) - aligned,
        "episodes_without_comparison": unmatched_episodes,
        "invalid_alignment_keys": invalid_ids,
        "method_counts": dict(methods), "tolerance_ns": _ALIGNMENT_NS,
        "max_skew_ns": max_skew, "dim_mismatch_count": mismatch_count,
        "compared_signals": dict(signal_counts),
        "signal_max_delta": {key: _round_hu(v) for key, v in signal_peaks.items()},
        "p95_delta": _round_hu(p95) if p95 is not None else None,
        "max_delta": _round_hu(peak[0]) if peak else None,
        "peak_signal": peak[4] if peak else None,
        "examples": examples,
    }
    if mismatch_count:
        findings.append({
            "code": "RT05", "severity": "ERROR", "subtype": "SUBSYSTEM_DIM_MISMATCH",
            "title": "Subsystem Signal Dimension Mismatch",
            "detail": f"Subsystem '{safe_name}' had {mismatch_count} shared signal(s) with mismatched dimensions.",
            "metrics": {"subsystem_name": safe_name, "dim_mismatch_count": mismatch_count},
            "examples": mismatches,
        })
    if overflow_count or invalid_ids or (not aligned and not mismatch_count):
        findings.append({
            "code": "RT05", "severity": "ERROR", "subtype": "SUBSYSTEM_INCOMPLETE_COMPARISON",
            "title": "Incomplete Subsystem Comparison",
            "detail": (
                f"Compared {aligned} tick(s) with '{safe_name}'. Check episode IDs, timestamps, "
                "frame keys and shared finite signals."
            ),
            "metrics": {"subsystem_name": safe_name, "aligned_ticks": aligned, "matched_ticks": matched,
                        "invalid_alignment_keys": invalid_ids, "non_finite_deltas": overflow_count},
            "examples": [],
        })
    elif aligned and partial and not mismatch_count:
        findings.append({
            "code": "RT05", "severity": "WARN", "subtype": "SUBSYSTEM_PARTIAL_COMPARISON",
            "title": "Partial Subsystem Comparison",
            "detail": (
                f"Compared {aligned} pair(s) from {len(whole_frames)} whole-system and "
                f"{len(subsystem_frames)} subsystem rows. Different sampling rates can leave rows unmatched."
            ),
            "metrics": {"aligned_ticks": aligned, "whole_ticks": len(whole_frames),
                        "subsystem_ticks": len(subsystem_frames), "episodes_without_comparison": unmatched_episodes},
            "examples": [],
        })
    if peak is None or p95 is None or (p95 <= 0.10 and peak[0] <= 0.50):
        return findings, info

    divergent = [p for p in peaks if p[0] > 0.10]
    where = divergent.index(peak)
    start = end = where
    while start and divergent[start - 1][3] == peak[3] and divergent[start - 1][1] + 1 == divergent[start][1]:
        start -= 1
    while end + 1 < len(divergent) and divergent[end + 1][3] == peak[3] and divergent[end + 1][1] == divergent[end][1] + 1:
        end += 1
    findings.append({
        "code": "RT05", "severity": "ERROR" if p95 > 0.25 or peak[0] > 0.50 else "WARN",
        "subtype": "SUBSYSTEM_WHOLE_SYSTEM_DIVERGENCE", "title": "Subsystem vs Whole-System Log Divergence",
        "detail": (
            f"Subsystem '{safe_name}' diverged across {len(divergent)}/{aligned} aligned ticks "
            f"(p95={info['p95_delta']}, max={info['max_delta']} on {peak[4]} at tick {peak[1]})."
        ),
        "metrics": {
            "subsystem_name": safe_name, "aligned_ticks": aligned, "divergent_ticks": len(divergent),
            "p95_delta": info["p95_delta"], "max_delta": info["max_delta"], "peak_signal": peak[4],
            "peak_tick": peak[1], "peak_subsystem_tick": peak[2], "episode_index": peak[3],
            "window_start_tick": divergent[start][1], "window_end_tick": divergent[end][1],
        },
        "examples": [
            {"tick": p[1], "subsystem_tick": p[2], "episode_index": p[3], "delta_l2": _round_hu(p[0]),
             "signal": p[4], "skew_ns": p[5]}
            for p in sorted(divergent, key=lambda item: -item[0])[:5]
        ],
    })
    return findings, info


def _runtime_integrity_findings(
    source: str,
    coverage: dict[str, Any] | None,
    undecoded: int,
    corrupt: int,
    non_finite: int,
) -> list[dict[str, Any]]:
    limits = [reason for reason in (coverage or {}).get("reasons", []) if reason.endswith("_row_limit")]
    if not (undecoded or corrupt or non_finite or limits):
        return []
    examples = [
        {key: row[key] for key in ("file", "reasons", "loaded_rows", "corrupt_lines", "corrupt_frames") if key in row}
        for row in (coverage or {}).get("files", []) if row["reasons"]
    ][:5]
    detail = (
        f"{source} had {undecoded} undecoded message(s), {corrupt} corrupt record(s), "
        f"and {non_finite} stripped non-finite value(s)."
    )
    if limits:
        detail += f" Scan limited to {coverage['loaded_rows']} rows."
    if examples:
        location = examples[0]
        detail += f" First affected file: {location['file']}"
        if location.get("corrupt_lines"):
            detail += f", line {location['corrupt_lines'][0]}"
        elif location.get("corrupt_frames"):
            detail += f", frame {location['corrupt_frames'][0]}"
        detail += "."
    return [{
        "code": "RT00", "severity": "ERROR", "subtype": "INCOMPLETE_TELEMETRY_DECODE",
        "title": "Incomplete Telemetry Decode", "detail": detail,
        "metrics": {"source": source, "undecoded_message_count": undecoded, "corrupt_line_count": corrupt,
                    "non_finite_value_count": non_finite, "limits": limits},
        "examples": examples,
    }]


def _has_runtime_evidence(frames: list[dict[str, Any]]) -> bool:
    """At least one recognized state, command, alert, or comparable clock interval."""
    previous: dict[str, Any] | None = None
    for fr in frames:
        if not isinstance(fr, dict):
            previous = None
            continue
        if (_extract_semantic_signals(fr) or _extract_quat(fr)[0] is not None or _extract_position(fr) is not None
                or _extract_scalar_speed(fr) is not None or _extract_clearance(fr) is not None
                or _opt_num(fr.get("angular_z_rps"), fr.get("kinetic_energy_j"), fr.get("penetration_depth_m")) is not None
                or "collision" in fr or "collision" in _as_dict(fr.get("contacts"))):
            return True
        if previous is not None and _extract_episode(previous) == _extract_episode(fr):
            if _extract_timestamp(previous) is not None and _extract_timestamp(fr) is not None:
                return True
            if any(_integer_id(previous.get(key)) and _integer_id(fr.get(key)) for key in ("seq", "frame_index")):
                return True
        previous = fr
    return False


def audit_runtime_telemetry(
    frames: list[dict[str, Any]],
    *,
    file_name: str,
    input_raw_sha256: str = "",
    urdf_artifact: dict[str, Any] | None = None,
    subsystem_frames: list[dict[str, Any]] | None = None,
    subsystem_name: str = "",
    subsystem_raw_sha256: str = "",
    subsystem_integrity: dict[str, Any] | None = None,
    input_coverage: dict[str, Any] | None = None,
    undecoded_message_count: int = 0,
    corrupt_line_count: int = 0,
    non_finite_value_count: int = 0,
    mcap_sources: dict[int, dict[int, McapChannelTiming]] | None = None,
    mcap_frame_ranges: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Run RT00-RT05 runtime, headless-sim & teleop silent-failure checks on parsed frames."""
    rt00_findings = _runtime_integrity_findings(
        "Input", input_coverage, undecoded_message_count, corrupt_line_count, non_finite_value_count
    )
    side = subsystem_integrity or {}
    sub_findings = _runtime_integrity_findings(
        "Subsystem", side.get("coverage"), side.get("undecoded_message_count", 0),
        side.get("corrupt_line_count", 0), side.get("non_finite_value_count", 0),
    )
    rt00_findings.extend(sub_findings)

    rt01_findings, rt01_info = _detect_rt01_clamping(frames, urdf_artifact=urdf_artifact)
    if mcap_sources is not None and mcap_frame_ranges is None:
        mcap_frame_ranges = [(0, len(frames))]
    rt02_findings, rt02_info = _detect_rt02_stale_triage(frames, mcap_frame_ranges=mcap_frame_ranges)
    mcap_timing = None
    if mcap_sources is not None:
        mcap_timing, transport_findings = _audit_mcap_timing(mcap_sources)
        rt02_findings.extend(transport_findings)
        rt02_info["non_monotonic_count"] += mcap_timing["totals"]["record_time_regressions"]
    rt03_findings, rt03_info = _detect_rt03_physical_invariants(frames, urdf_artifact=urdf_artifact)
    rt04_findings, rt04_info = _detect_rt04_false_alerts(
        frames,
        clamp_ticks=rt01_info["clamp_tick_set"],
        stale_ticks=rt02_info["stale_tick_set"],
        anomaly_ticks=rt03_info["anomaly_tick_set"],
    )
    if not (rt00_findings or rt04_info["total_alerts"] or mcap_sources or _has_runtime_evidence(frames)):
        rt00_findings.append({
            "code": "RT00", "severity": "ERROR", "subtype": "NO_RUNTIME_EVIDENCE",
            "title": "No Usable Runtime Evidence",
            "detail": "No recognized control, motion, alert or comparable clock samples were available.",
            "metrics": {"frame_count": len(frames)}, "examples": [],
        })
    rt05_findings: list[dict[str, Any]] = []
    rt05_info: dict[str, Any] = {"aligned_ticks": 0, "p95_delta": 0.0, "max_delta": 0.0}
    if subsystem_frames is not None:
        rt05_findings, rt05_info = _detect_rt05_subsystem_diff(
            frames, subsystem_frames, subsystem_name=subsystem_name or "subsystem"
        )
        rt05_info["file_name"] = Path(subsystem_name).name or "subsystem"
        rt05_info["input_raw_sha256"] = subsystem_raw_sha256
        if side.get("coverage"):
            rt05_info["coverage"] = side["coverage"]
        if sub_findings:
            rt05_info["status"] = "INCOMPLETE"

    findings = rt00_findings + rt01_findings + rt02_findings + rt03_findings + rt04_findings + rt05_findings
    error_count = sum(1 for f in findings if f["severity"] == "ERROR")
    warn_count = sum(1 for f in findings if f["severity"] == "WARN")
    verdict = "FAIL" if error_count > 0 else ("WARN" if warn_count > 0 else "PASS")

    summary = {
        "undecoded_message_count": undecoded_message_count,
        "corrupt_line_count": corrupt_line_count,
        "non_finite_value_count": non_finite_value_count,
        "clamp_window_count": rt01_info["clamp_window_count"],
        "clamp_tick_count": len(rt01_info["clamp_tick_set"]),
        "p95_tracking_error": rt01_info["p95_tracking_error"],
        "driver_stall_count": rt02_info["driver_stall_count"],
        "dds_drop_count": rt02_info["dds_drop_count"],
        "backpressure_count": rt02_info["backpressure_count"],
        "non_monotonic_count": rt02_info["non_monotonic_count"],
        "stale_jump_count": rt02_info["stale_jump_count"],
        "physical_anomaly_count": rt03_info["total_anomaly_count"],
        "total_alerts": rt04_info["total_alerts"],
        "confirmed_faults": rt04_info["confirmed_faults"],
        "false_alerts": rt04_info["false_alerts"],
        "false_alert_rate_pct": rt04_info["false_alert_rate_pct"],
        "signal_to_noise_ratio": rt04_info["signal_to_noise_ratio"],
        "subsystem_aligned_ticks": rt05_info["aligned_ticks"],
        "subsystem_p95_delta": rt05_info["p95_delta"],
        "subsystem_max_delta": rt05_info["max_delta"],
    }
    if mcap_timing is not None:
        totals = mcap_timing["totals"]
        summary.update({
            "mcap_channel_count": len(mcap_timing["channels"]),
            "mcap_record_gap_intervals": totals["record_gap_intervals"],
            "mcap_counter_jump_intervals": totals["counter_jump_intervals"],
            "mcap_corroborated_gap_intervals": totals["corroborated_gap_intervals"],
            "mcap_estimated_missing_sequence_values": totals["estimated_missing_sequence_values"],
        })
    for metric in ("recorded_time_gap_count", "counter_gap_count"):
        if rt02_info[metric]:
            summary[metric] = rt02_info[metric]

    digest_payload = {
        "schemaVersion": "wf-runtime-audit-v2",
        "fileName": Path(file_name).name,
        "inputRawSha256": input_raw_sha256,
        "frameCount": len(frames),
        "verdict": verdict,
        "errorCount": error_count,
        "warnCount": warn_count,
        "findings": [
            {
                "code": f["code"],
                "severity": f["severity"],
                "subtype": f.get("subtype", ""),
                "metrics": f.get("metrics", {}),
            }
            for f in findings
        ],
        "summary": summary,
    }
    if mcap_timing is not None:
        digest_payload["mcapTiming"] = mcap_timing
    if subsystem_frames is not None:
        digest_payload["subsystem"] = rt05_info
    if input_coverage and input_coverage["status"] != "complete":
        digest_payload["inputCoverage"] = input_coverage
    if urdf_artifact:
        digest_payload["robotModel"] = {
            "file_name": Path(urdf_artifact.get("file_name", "")).name,
            "input_raw_sha256": urdf_artifact.get("input_raw_sha256", ""),
            "parsed_sha256": hashlib.sha256(
                json.dumps(urdf_artifact, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
    runtime_audit_sha256 = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    coverage_status = rt05_info.get("status", "COMPLETE")
    if rt00_findings:
        coverage_status = "INCOMPLETE"
    elif coverage_status == "COMPLETE" and any(
        f["subtype"] == "MCAP_TIMING_CAPTURE_TRUNCATED" for f in rt02_findings
    ):
        coverage_status = "PARTIAL"
    report = {
        "schemaVersion": "wf-runtime-audit-v2",
        "coverage_status": coverage_status,
        "file_name": Path(file_name).name,
        "input_raw_sha256": input_raw_sha256,
        "frame_count": len(frames),
        "verdict": verdict,
        "passed": error_count == 0,
        "error_count": error_count,
        "warn_count": warn_count,
        "findings": findings,
        "summary": summary,
        "runtime_audit_sha256": runtime_audit_sha256,
    }
    if mcap_timing is not None:
        report["mcap_timing"] = mcap_timing
    if input_coverage is not None:
        report["input_coverage"] = input_coverage
    if subsystem_frames is not None:
        report["subsystem"] = rt05_info
    if urdf_artifact:
        report["robot_model"] = digest_payload["robotModel"]
    return report
