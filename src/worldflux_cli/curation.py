"""Pre-training LeRobot dataset curation, IQR outlier quarantine, and calibration drift auditor."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
from typing import Any

from .command_response import adjacent, scan_responses
from .lerobot_audit import _is_finite_num, audit_lerobot_dataset_checks

_MAX_RESPONSE_PAIRS = 8_000_000


def _opt_num(*vals: Any) -> float | None:
    for v in vals:
        if _is_finite_num(v):
            return float(v)
    return None


def _population_stddev(values: list[float]) -> float:
    """Keep variance in range even when the unscaled squares exceed binary64."""
    lo, hi = min(values), max(values)
    if lo == hi:
        return 0.0
    # Subtract a nearby endpoint before scaling to preserve small differences.
    # Across zero the full range can overflow, so scale from zero instead.
    origin = 0.0 if lo < 0 < hi else lo
    scale = max(-lo, hi) if lo < 0 < hi else hi - lo
    scaled = [(v - origin) / scale for v in values]
    mean = math.fsum(scaled) / len(scaled)
    variance = math.fsum((x - mean) ** 2 for x in scaled) / len(scaled)
    # A population in [-1, 1] has variance <= 1, even at the float limit.
    return scale * math.sqrt(min(variance, 1.0))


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


def _nearest_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.floor(q * (len(s) - 1)))))
    return s[idx]


def _linear_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _detect_timestamp_scale(timestamps: list[float | None], episodes: list[int]) -> float:
    valid = [t for t in timestamps if t is not None]
    if not valid:
        return 1.0
    max_abs = max(abs(t) for t in valid)
    if max_abs > 1e16:
        return 1e9
    if max_abs > 1e13:
        return 1e6
    if max_abs > 1e11:
        return 1e3
    pos_deltas = [
        timestamps[i] - timestamps[i - 1]
        for i in range(1, len(timestamps))
        if episodes[i] == episodes[i - 1]
        and timestamps[i - 1] is not None
        and timestamps[i] is not None
        and timestamps[i] > timestamps[i - 1]
    ]
    if pos_deltas:
        med_dt = statistics.median(pos_deltas)
        if med_dt >= 1e6:
            return 1e9
        if med_dt >= 5e3:
            return 1e6
        if med_dt >= 5.0:
            return 1e3
    return 1.0


class _CommandHolds:
    """Measure time spent inside one fixed command band for at least half a second."""

    def __init__(self, threshold: float, delta_mode: bool, velocity_dims: list[int]):
        self.threshold = threshold
        self.delta_mode = delta_mode
        self.velocity = set(velocity_dims)
        self.anchor: list[float] | None = None
        self.displacement: dict[int, float] = {}
        self.first = self.last = 0
        self.last_completed_end: int | None = None
        self.duration = self.elapsed = self.held = 0.0
        self.measured = self.runs = 0
        self.examples: list[dict[str, Any]] = []

    def _finish(self) -> None:
        if self.duration >= 0.5 - 1e-9:
            self.held += self.duration
            self.runs += 1
            self.last_completed_end = self.last
            if len(self.examples) < 10:
                self.examples.append({
                    "start_row": self.first, "end_row": self.last,
                    "duration_s": _round_hu(self.duration, 6),
                })
        self.anchor = None
        self.displacement.clear()
        self.duration = 0.0

    def step(
        self, index: int, previous: list[float], current: list[float],
        axes: list[int], dt: float | None, *, quiet: bool,
    ) -> None:
        if dt is None or not 0 < dt <= 0.5 or len(previous) != len(current):
            self._finish()
            return
        self.measured += 1
        self.elapsed += dt
        if not quiet:
            self._finish()
            return
        if self.last != index - 1:
            self._finish()
        if self.anchor is None:
            self.first, self.anchor = index - 1, previous
        for axis in (self.velocity.union(axes) if self.velocity else axes):
            if axis >= len(current):
                self._finish()
                return
            if self.delta_mode or axis in self.velocity:
                increment = current[axis] * (dt if axis in self.velocity else 1.0)
                offset = self.displacement.get(axis, 0.0) + increment
                self.displacement[axis] = offset
            else:
                offset = current[axis] - self.anchor[axis]
            if abs(offset) >= self.threshold:
                self._finish()
                return
        self.duration += dt
        self.last = index

    def evidence(self, count: int) -> dict[str, Any]:
        self._finish()
        return {
            "timed_transitions": self.measured,
            "observed_s": _round_hu(self.elapsed, 6),
            "held_s": _round_hu(self.held, 6),
            "fraction": _round_hu(self.held / self.elapsed, 4) if self.elapsed else None,
            "complete": self.measured == count - 1 and self.elapsed >= 0.5 - 1e-9,
            "run_count": self.runs,
            "examples": self.examples,
        }



def curate_frames(
    frames: list[dict[str, Any]],
    *,
    file_name: str,
    input_raw_sha256: str = "",
    k_iqr: float = 1.5,
    vel_threshold: float = 0.005,
    chunk_size: int = 16,
    arm_length_cm: float | None = None,
    repo_id: str = "<your-hf-repo-id>",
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
    """Run deterministic pre-training dataset quality, IQR outlier quarantine, and calibration drift checks."""
    if not math.isfinite(k_iqr) or k_iqr < 0.0:
        raise ValueError(f"k_iqr must be finite and >= 0, got {k_iqr}")
    if not math.isfinite(vel_threshold) or vel_threshold < 0.0:
        raise ValueError(f"vel_threshold must be finite and >= 0, got {vel_threshold}")
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    dataset_checks = audit_lerobot_dataset_checks(
        frames,
        dataset_dir=dataset_dir,
        source_coverage=source_coverage,
        eval_episodes=eval_episodes,
        urdf_artifact=urdf_artifact,
        check_video=check_video,
        fps_tolerance_pct=fps_tolerance_pct,
        max_gripper_chatter_ratio=max_gripper_chatter_ratio,
        gripper_dims=gripper_dims,
        action_space=action_space,
        follow_symlinks=follow_symlinks,
    )
    delta_control = dataset_checks["action_space"] == "delta"
    velocity_dims = dataset_checks["velocity_command_dims"]
    action_records: list[dict[str, Any]] = []
    source_counts: dict[int, int] = {}
    nan_inf_count = 0

    invalid_samples: list[dict[str, Any]] = []
    for row_index, fr in enumerate(frames):
        ep_raw = fr.get("episode_index")
        ep_idx = int(ep_raw) if _is_finite_num(ep_raw) else 0
        source_pos = source_counts.get(ep_idx, 0)
        source_counts[ep_idx] = source_pos + 1
        act = fr.get("action")
        if not isinstance(act, list) or not act:
            continue
        clean_a: list[float] = []
        valid_a_mask: list[bool] = []
        row_has_nan = False
        for x in act:
            if _is_finite_num(x):
                clean_a.append(float(x))
                valid_a_mask.append(True)
            else:
                nan_inf_count += 1
                row_has_nan = True
                clean_a.append(0.0)
                valid_a_mask.append(False)

        st = fr.get("observation.state")
        clean_s: list[float] | None = None
        valid_s_mask: list[bool] | None = None
        if isinstance(st, list) and st:
            clean_s = []
            valid_s_mask = []
            for x in st:
                if _is_finite_num(x):
                    clean_s.append(float(x))
                    valid_s_mask.append(True)
                else:
                    nan_inf_count += 1
                    row_has_nan = True
                    clean_s.append(0.0)
                    valid_s_mask.append(False)

        fi_raw = fr.get("frame_index")
        frame_idx = int(fi_raw) if _is_finite_num(fi_raw) else None
        ts_val = _opt_num(fr.get("timestamp"), fr.get("ts"), fr.get("time"))
        if row_has_nan and len(invalid_samples) < 10:
            for field, mask in (("action", valid_a_mask), ("observation.state", valid_s_mask)):
                if mask and not all(mask):
                    invalid_samples.append({
                        "row_index": row_index, "episode_index": ep_idx, "frame_index": frame_idx,
                        "field": field, "dimensions": [i for i, valid in enumerate(mask) if not valid][:20],
                    })

        action_records.append(
            {
                "ep": ep_idx,
                "source_pos": source_pos,
                "frame_idx": frame_idx,
                "ts": ts_val,
                "action": clean_a,
                "valid_a": valid_a_mask,
                "state": clean_s,
                "valid_s": valid_s_mask,
                "has_nan": row_has_nan,
            }
        )

    if not action_records:
        return {
            "present": False,
            "file_name": file_name,
            "input_raw_sha256": input_raw_sha256,
            "episode_count": 0,
            "total_frames": 0,
            "nan_inf_count": 0,
            "zero_variance_action_dims": [],
            "zero_variance_state_dims": [],
            "saturated_action_dims": [],
            "discrete_gripper_dims": [],
            "short_episode_indices": [],
            "quarantine_episode_indices": [],
            "keep_episode_indices": [],
            "calibration_drift": {
                "present": False,
                "verdict": "not_evaluated",
                "stable_frames": 0,
                "max_abs_offset": 0.0,
                "worst_joint": None,
                "estimated_ee_error_cm": None,
                "joints": [],
            },
            "episodes": [],
            "lerobot_delete_command": "",
            "dataset_checks": {**dataset_checks, "passed": False, "verdict": "NOT_EVALUATED"},
            "review_episode_indices": [],
            "matched_constant_dims": [],
            "curation_sha256": "",
        }

    base_action_dim = min(len(r["action"]) for r in action_records)
    finite_action_by_dim: list[list[float]] = [[] for _ in range(base_action_dim)]
    for r in action_records:
        for d in range(base_action_dim):
            if r["valid_a"][d]:
                finite_action_by_dim[d].append(r["action"][d])

    discrete_gripper_dims: list[int] = []
    detected_grippers = set(dataset_checks["detected_gripper_dims"])
    if base_action_dim >= 6 or detected_grippers:
        for d in range(base_action_dim):
            if base_action_dim < 6 and d not in detected_grippers:
                continue
            vals = finite_action_by_dim[d]
            if not vals:
                continue
            uniq = {round(v, 3) for v in vals}
            if d not in velocity_dims and 2 <= len(uniq) <= 3 and (max(uniq) - min(uniq)) > 0.0:
                discrete_gripper_dims.append(d)
    gripper_set = set(discrete_gripper_dims)
    # Avoid mixing velocity controls with positions in derivative norms.
    cont_indices = [d for d in range(base_action_dim) if d not in gripper_set and d not in velocity_dims]
    if not cont_indices:
        cont_indices = list(range(base_action_dim))
        discrete_gripper_dims = []
        gripper_set = set()

    zero_variance_action_dims: list[int] = []
    saturated_action_dims: list[int] = []
    for d in range(base_action_dim):
        vals = finite_action_by_dim[d]
        if len(vals) >= 2 and _population_stddev(vals) < 1e-8:
            zero_variance_action_dims.append(d)
        elif d not in gripper_set and d not in detected_grippers and d not in velocity_dims and len(vals) >= 10:
            lo = min(vals)
            hi = max(vals)
            if (hi - lo) > 1e-4:
                edge_hits = sum(1 for v in vals if abs(v - lo) <= 1e-4 or abs(v - hi) <= 1e-4)
                # Repeated exact extrema in an otherwise continuous channel
                # can indicate clipping. A stop or joint limit can also explain it.
                endpoint = max((lo, hi), key=vals.count)
                pileup = vals.count(endpoint)
                visits = sum(value == endpoint and (i == 0 or vals[i-1] != endpoint)
                             for i, value in enumerate(vals))
                if (edge_hits / len(vals)) >= 0.80 or (
                    visits > 1 and pileup >= max(8, 0.05 * len(vals)) and len(set(vals)) >= 32
                ):
                    saturated_action_dims.append(d)

    state_rows = [r for r in action_records if r["state"] is not None]
    zero_variance_state_dims: list[int] = []
    if state_rows:
        base_state_dim = min(len(r["state"]) for r in state_rows if r["state"] is not None)
        for d in range(base_state_dim):
            s_vals = [
                r["state"][d]
                for r in state_rows
                if r["state"] is not None and r["valid_s"] is not None and r["valid_s"][d]
            ]
            if len(s_vals) >= 2 and _population_stddev(s_vals) < 1e-8:
                zero_variance_state_dims.append(d)

    # A coordinate held at the same position on both sides can simply be a
    # parked joint. Keep reporting it without failing an otherwise moving arm.
    matched_constant_dims = []
    if (len(state_rows) == len(action_records) and len(zero_variance_action_dims) < base_action_dim
            and not delta_control):
        matched_constant_dims = [
            d for d in zero_variance_action_dims if d in zero_variance_state_dims
            and all(r["valid_a"][d] and r["valid_s"][d] and
                    abs(r["action"][d] - r["state"][d]) <= vel_threshold for r in state_rows)
        ]

    ts_scale = _detect_timestamp_scale(
        [r["ts"] for r in action_records],
        [r["ep"] for r in action_records],
    )

    # Group by episode_index in ascending order for deterministic metrics & drift evaluation
    ep_groups: dict[int, list[dict[str, Any]]] = {}
    for r in action_records:
        ep_groups.setdefault(r["ep"], []).append(r)
    sorted_ep_ids = sorted(ep_groups.keys())

    # Calibration drift over stable consecutive frame pairs across episodes
    pair_rows = [r for r in action_records if r["state"] is not None]
    has_state_pairs = len(pair_rows) > 0 and not delta_control
    joint_diffs: list[list[float]] = []
    pair_dim = 0
    if has_state_pairs:
        pair_dim = min(min(len(r["action"]), len(r["state"])) for r in pair_rows if r["state"] is not None)
        joint_diffs = [[] for _ in range(pair_dim)]

    episodes_raw: list[dict[str, Any]] = []
    response_axes = [] if delta_control else [
        d for d in cont_indices if d not in velocity_dims and d not in detected_grippers
    ]
    response_budget = _MAX_RESPONSE_PAIRS
    for ep_id in sorted_ep_ids:
        recs = ep_groups[ep_id]
        ep_has_nan = any(r["has_nan"] for r in recs)
        valid_ts = [r["ts"] for r in recs if r["ts"] is not None]
        if len(valid_ts) >= 2 and valid_ts[-1] > valid_ts[0]:
            duration_s = _round_hu((valid_ts[-1] - valid_ts[0]) / ts_scale, 4)
        else:
            duration_s = _round_hu(max(0, len(recs) - 1) / 30.0, 4)

        non_mono_ts = 0
        transitions = 0
        motionless_count = 0
        holds = _CommandHolds(vel_threshold, delta_control, velocity_dims)
        peak_vel = 0.0
        peak_step = peak_dim = None
        peak_position = 0
        peak_after_hold = False
        jerk_mags: list[float] = []
        prev_vel: list[float] | None = None
        prev_acc: list[float] | None = None

        for i in range(1, len(recs)):
            prev_r = recs[i - 1]
            cur_r = recs[i]
            fi_cur = cur_r["frame_idx"]
            if not adjacent(prev_r, cur_r):
                prev_vel = None
                prev_acc = None
                continue

            ts_prev, ts_cur = prev_r["ts"], cur_r["ts"]
            if ts_prev is not None and ts_cur is not None and ts_cur <= ts_prev:
                non_mono_ts += 1
            if not all(prev_r["valid_a"]) or not all(cur_r["valid_a"]):
                prev_vel = None
                prev_acc = None
                continue
            raw_dt = ((ts_cur - ts_prev) / ts_scale) if (ts_prev is not None and ts_cur is not None) else None
            non_mono = raw_dt is not None and raw_dt <= 0.0
            if raw_dt is not None and raw_dt > 0.5:
                prev_vel = None
                prev_acc = None
                continue

            dt = max(1e-3, raw_dt) if (raw_dt is not None and not non_mono) else (1.0 / 30.0)
            transitions += 1

            prev_a, cur_a = prev_r["action"], cur_r["action"]
            dim = min(len(prev_a), len(cur_a))
            active_cont = [d for d in cont_indices if d < dim]
            if not active_cont:
                active_cont = list(range(dim))

            max_da = max(abs(cur_a[d] - prev_a[d]) for d in active_cont)
            active_command = (
                (delta_control and any(abs(cur_a[d]) >= vel_threshold for d in active_cont))
                or any(d < dim and abs(cur_a[d]) >= vel_threshold for d in velocity_dims)
            )
            quiet = max_da < vel_threshold and not active_command
            if quiet:
                motionless_count += 1
            holds.step(cur_r["source_pos"], prev_a, cur_a, active_cont, raw_dt, quiet=quiet)

            if non_mono:
                prev_vel = None
                prev_acc = None
            else:
                vel = [(cur_a[d] - prev_a[d]) / dt for d in active_cont]
                v_mag = math.hypot(*vel)
                if not math.isfinite(v_mag):
                    raise ValueError("Action velocity exceeds the numeric range.")
                if v_mag > peak_vel:
                    peak_vel = v_mag
                    peak_position = i
                    peak_after_hold = holds.last_completed_end == prev_r["source_pos"]
                    peak_step = fi_cur if fi_cur is not None else cur_r["source_pos"]
                    peak_dim = active_cont[max(range(len(vel)), key=lambda d: abs(vel[d]))]
                if prev_vel is not None and len(prev_vel) == len(vel):
                    acc = [(vel[k] - prev_vel[k]) / dt for k in range(len(vel))]
                    if prev_acc is not None and len(prev_acc) == len(acc):
                        j_mag = math.hypot(*((a - b) / dt for a, b in zip(acc, prev_acc)))
                        if not math.isfinite(j_mag):
                            raise ValueError("Action jerk exceeds the numeric range.")
                        jerk_mags.append(j_mag)
                    prev_acc = acc
                prev_vel = vel

            if (
                pair_dim > 0
                and prev_r["state"] is not None
                and cur_r["state"] is not None
                and not prev_r["has_nan"]
                and not cur_r["has_nan"]
            ):
                max_da_all = max(abs(cur_a[d] - prev_a[d]) for d in range(pair_dim))
                max_ds_all = max(abs(cur_r["state"][d] - prev_r["state"][d]) for d in range(pair_dim))
                if max_da_all < vel_threshold and max_ds_all < vel_threshold:
                    for d in range(pair_dim):
                        offset = cur_a[d] - cur_r["state"][d]
                        if not math.isfinite(offset):
                            raise ValueError("Calibration offset exceeds the numeric range.")
                        joint_diffs[d].append(offset)

        hold = holds.evidence(source_counts[ep_id])
        response_summary, response, peak_response = scan_responses(
            recs, response_axes, ts_scale, response_budget,
            peak_at=peak_position, peak_dim=peak_dim, after_hold=peak_after_hold,
        )
        response_budget -= response_summary["examined_pairs"]
        if response:
            response = dict(response)
            for key in ("command_delta", "observed_s", "response_s", "reached_s"):
                if response[key] is not None:
                    response[key] = _round_hu(response[key], 6)
        episodes_raw.append(
            {
                "episode_index": ep_id,
                "frame_count": len(recs),
                "duration_s": duration_s,
                "non_monotonic_ts_count": non_mono_ts,
                "median_jerk": _round_hu(_nearest_quantile(jerk_mags, 0.5), 2),
                "p95_jerk": _round_hu(_nearest_quantile(jerk_mags, 0.95), 2),
                "peak_action_vel": _round_hu(peak_vel, 4),
                "peak_velocity_frame": peak_step,
                "peak_velocity_dim": peak_dim,
                "command_response": response,
                "command_response_summary": response_summary,
                "peak_response": peak_response,
                "missing_action_count": source_counts[ep_id] - len(recs),
                "command_holds": hold,
                "small_step_count": motionless_count,
                "valid_transition_count": transitions,
                "motionless_frac": _round_hu((motionless_count / transitions) if transitions > 0 else 0.0, 4),
                "final_action": [recs[-1]["action"][d] for d in cont_indices if d < len(recs[-1]["action"])],
                "has_nan": ep_has_nan,
            }
        )

    # Final-pose distance from across-episode mean final action
    if len(episodes_raw) >= 2 and cont_indices:
        pose_len = min(len(ep["final_action"]) for ep in episodes_raw)
        if pose_len > 0:
            mean_final = [
                sum(ep["final_action"][k] for ep in episodes_raw) / len(episodes_raw)
                for k in range(pose_len)
            ]
            for ep in episodes_raw:
                dist = math.dist(ep["final_action"][:pose_len], mean_final)
                if not math.isfinite(dist):
                    raise ValueError("Final pose distance exceeds the numeric range.")
                ep["final_pose_dist"] = _round_hu(dist, 4)
        else:
            for ep in episodes_raw:
                ep["final_pose_dist"] = 0.0
    else:
        for ep in episodes_raw:
            ep["final_pose_dist"] = 0.0

    # Calibration drift summary
    if not has_state_pairs:
        calibration_drift: dict[str, Any] = {
            "present": False,
            "verdict": "not_evaluated",
            "stable_frames": 0,
            "max_abs_offset": 0.0,
            "worst_joint": None,
            "estimated_ee_error_cm": None,
            "joints": [],
        }
    else:
        stable_count = len(joint_diffs[0]) if joint_diffs else 0
        if stable_count == 0:
            calibration_drift = {
                "present": True,
                "verdict": "no_stable_frames",
                "stable_frames": 0,
                "max_abs_offset": 0.0,
                "worst_joint": None,
                "estimated_ee_error_cm": None,
                "joints": [],
            }
        else:
            joints_out: list[dict[str, Any]] = []
            max_abs_offset = 0.0
            worst_joint: int | None = None
            worst_verdict = "ok"
            for d in range(pair_dim):
                diffs_d = joint_diffs[d]
                raw_mean = statistics.mean(diffs_d)
                mean_off = _round_hu(raw_mean, 4)
                std_off = _round_hu(_population_stddev(diffs_d), 4)
                abs_off = abs(mean_off)
                if abs_off >= 0.15:
                    j_verdict = "significant_offset"
                elif abs_off >= 0.05:
                    j_verdict = "mild_offset"
                else:
                    j_verdict = "ok"
                if abs_off > max_abs_offset or worst_joint is None:
                    max_abs_offset = abs_off
                    worst_joint = d
                if j_verdict == "significant_offset" or (j_verdict == "mild_offset" and worst_verdict == "ok"):
                    worst_verdict = j_verdict
                joints_out.append(
                    {
                        "joint_index": d,
                        "mean_offset": mean_off,
                        "std_offset": std_off,
                        "verdict": j_verdict,
                    }
                )
            est_ee_cm: float | None = None
            if arm_length_cm is not None and arm_length_cm > 0 and max_abs_offset > 0:
                est_ee_cm = _round_hu(
                    float(arm_length_cm) * 2.0 * math.sin(min(max_abs_offset, math.pi) / 2.0),
                    2,
                )
            calibration_drift = {
                "present": True,
                "verdict": worst_verdict,
                "stable_frames": stable_count,
                "max_abs_offset": _round_hu(max_abs_offset, 4),
                "worst_joint": worst_joint,
                "estimated_ee_error_cm": est_ee_cm,
                "joints": joints_out,
            }

    # IQR outlier fences across episodes when >= 4 episodes exist
    use_iqr = len(episodes_raw) >= 4
    dur_hi = float("inf")
    dur_lo = float("-inf")
    jerk_hi = float("inf")
    vel_hi = float("inf")
    hes_hi = 0.65
    held_fractions = [
        ep["command_holds"]["fraction"] for ep in episodes_raw if ep["command_holds"]["complete"]
    ]
    pose_hi = float("inf")
    duration_min, duration_max = 0.0, math.inf
    jerk_extreme = vel_extreme = math.inf
    velocity_review = duration_review = math.inf
    if use_iqr:
        durs = [ep["duration_s"] for ep in episodes_raw]
        dq1, dq3 = _linear_quantile(durs, 0.25), _linear_quantile(durs, 0.75)
        diqr = dq3 - dq1
        dur_hi = dq3 + k_iqr * diqr
        if diqr > 0.0:
            dur_lo = dq1 - k_iqr * diqr
        duration_min = min(dq1 - 2 * k_iqr * diqr, statistics.median(durs) / 2)
        duration_max = max(dq3 + 2 * k_iqr * diqr, statistics.median(durs) * 2)
        duration_review = statistics.median(durs)

        jerks = [ep["p95_jerk"] for ep in episodes_raw]
        jq1, jq3 = _linear_quantile(jerks, 0.25), _linear_quantile(jerks, 0.75)
        jerk_hi = jq3 + k_iqr * (jq3 - jq1)
        jerk_extreme = max(jq3 + 2 * k_iqr * (jq3 - jq1), statistics.median(jerks) * 2)

        vels = [ep["peak_action_vel"] for ep in episodes_raw]
        vq1, vq3 = _linear_quantile(vels, 0.25), _linear_quantile(vels, 0.75)
        vel_hi = vq3 + k_iqr * (vq3 - vq1)
        vel_extreme = max(vq3 + 2 * k_iqr * (vq3 - vq1), statistics.median(vels) * 2)
        velocity_review = 1.5 * statistics.median(vels)

        if len(held_fractions) >= 4:
            hq1 = _linear_quantile(held_fractions, 0.25)
            hq3 = _linear_quantile(held_fractions, 0.75)
            hes_hi = max(0.35, hq3 + k_iqr * (hq3 - hq1))

        poses = [ep["final_pose_dist"] for ep in episodes_raw]
        pq1, pq3 = _linear_quantile(poses, 0.25), _linear_quantile(poses, 0.75)
        pose_hi = pq3 + k_iqr * (pq3 - pq1)

    short_episode_indices: list[int] = []
    episodes_out: list[dict[str, Any]] = []
    for ep in episodes_raw:
        reasons: list[str] = []
        review: list[str] = []
        notices: list[str] = []
        if ep["frame_count"] < chunk_size:
            reasons.append("too_short_for_chunk")
            short_episode_indices.append(ep["episode_index"])
        if ep["has_nan"]:
            reasons.append("nan_inf_values")
        if ep["non_monotonic_ts_count"] > 0:
            reasons.append("non_monotonic_timestamps")
        response = ep["command_response"]
        proof = ep["command_response_summary"]
        if not proof["complete"]:
            review.append("command_response_limit")
        if response and response["status"] == "persistent_gap":
            reasons.append("untracked_command_step")
        elif response and response["status"] == "uncertain":
            review.append("command_response_uncertain")
        if use_iqr:
            if ep["duration_s"] > dur_hi or ep["duration_s"] < dur_lo:
                extreme = ep["duration_s"] < duration_min or ep["duration_s"] > duration_max
                unusual = ep["duration_s"] < duration_review / 1.5 or ep["duration_s"] > duration_review * 1.5
                (reasons if extreme else review if unusual else notices).append("duration_outlier")
            # Speed and jerk share samples. Neither independently corroborates
            # the other, even when both exceed their outer fences.
            peak_response = ep["peak_response"]
            jump = ep["peak_action_vel"] > vel_extreme and bool(peak_response and peak_response["corroboration"])
            velocity_notes = review if ep["peak_action_vel"] > velocity_review else notices
            if ep["p95_jerk"] > jerk_hi and ep["p95_jerk"] > 1e-3:
                (reasons if jump and ep["p95_jerk"] > jerk_extreme else velocity_notes).append("high_jerk_outlier")
            if ep["peak_action_vel"] > vel_hi and ep["peak_action_vel"] > 1e-3:
                gradual = peak_response and (
                    peak_response["status"] == "continued"
                    or (peak_response["status"] == "tracked"
                        and peak_response["response_s"] < peak_response["reached_s"])
                )
                (reasons if jump else notices if gradual else velocity_notes).append("peak_velocity_outlier")
            if ep["final_pose_dist"] > pose_hi and ep["final_pose_dist"] > 1e-3:
                notices.append("final_pose_drift")
        # A slow continuous trajectory can have nearly 100% small steps.
        # Only time corroborated against a fixed anchor can justify exclusion.
        hold = ep["command_holds"]
        if not hold["complete"]:
            if ep["motionless_frac"] >= 0.65 or (hold["fraction"] or 0) >= 0.65:
                review.append("motion_timing_incomplete")
        elif (hold["fraction"] > hes_hi if len(held_fractions) >= 4 else hold["fraction"] >= 0.65):
            (reasons if hold["fraction"] >= 0.5 else review).append("excessive_hesitation")
        elif ep["motionless_frac"] >= 0.65 and hold["fraction"] < 0.35:
            notices.append("small_steps_with_limited_hold_time")

        episodes_out.append(
            {
                "episode_index": ep["episode_index"],
                "frame_count": ep["frame_count"],
                "duration_s": ep["duration_s"],
                "non_monotonic_ts_count": ep["non_monotonic_ts_count"],
                "median_jerk": ep["median_jerk"],
                "p95_jerk": ep["p95_jerk"],
                "peak_action_vel": ep["peak_action_vel"],
                "peak_velocity_frame": ep["peak_velocity_frame"],
                "peak_velocity_dim": ep["peak_velocity_dim"],
                "command_response": response,
                "command_response_summary": proof,
                "missing_action_count": ep["missing_action_count"],
                "motionless_frac": ep["motionless_frac"],
                "command_holds": hold,
                "small_step_count": ep["small_step_count"],
                "valid_transition_count": ep["valid_transition_count"],
                "final_pose_dist": ep["final_pose_dist"],
                "reasons": reasons,
                "review_reasons": review,
                "notices": notices,
                "quarantined": len(reasons) > 0,
            }
        )

    extra_reasons_map = dataset_checks["extra_quarantine_reasons"]
    for ep_entry in episodes_out:
        extras = extra_reasons_map.get(ep_entry["episode_index"], [])
        for rname in extras:
            if rname not in ep_entry["reasons"]:
                ep_entry["reasons"].append(rname)
        ep_entry["quarantined"] = len(ep_entry["reasons"]) > 0

    episodes_ranked = sorted(
        episodes_out,
        key=lambda e: (-len(e["reasons"]), -e["p95_jerk"], -e["motionless_frac"], e["episode_index"]),
    )
    quarantine_episode_indices = sorted(e["episode_index"] for e in episodes_out if e["quarantined"])
    keep_episode_indices = sorted(e["episode_index"] for e in episodes_out if not e["quarantined"])
    review_indices = sorted(e["episode_index"] for e in episodes_out if not e["quarantined"] and e["review_reasons"])
    safe_repo_id = shlex.quote(str(repo_id).replace("\r", " ").replace("\n", " "))
    lerobot_delete_command = (
        f"lerobot-edit-dataset --repo-id {safe_repo_id} --operation.type delete_episodes "
        f'--operation.episode_indices "{json.dumps(quarantine_episode_indices, separators=(",", ":"))}"'
        if quarantine_episode_indices
        else ""
    )

    digest_payload = {
        "schemaVersion": "wf-curate-v1",
        "fileName": file_name,
        "episodeCount": len(episodes_out),
        "totalFrames": len(action_records),
        "quarantinedEpisodes": quarantine_episode_indices,
        "keepEpisodes": keep_episode_indices,
        "zeroVarianceActionDims": zero_variance_action_dims,
        "zeroVarianceStateDims": zero_variance_state_dims,
        "shortEpisodes": sorted(short_episode_indices),
        "calibrationVerdict": calibration_drift["verdict"],
        "maxCalibrationOffset": _json_num(calibration_drift["max_abs_offset"], 4),
        "nanInfCount": nan_inf_count,
    }
    if dataset_checks["findings"] or dataset_dir is not None:
        digest_payload["videoCheckStatus"] = dataset_checks["video_check_status"]
        digest_payload["datasetChecksSha256"] = dataset_checks["checks_sha256"]
    if review_indices:
        digest_payload["reviewEpisodes"] = review_indices
    if matched_constant_dims:
        digest_payload["matchedConstantDims"] = matched_constant_dims
    canonical = json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    curation_sha256 = hashlib.sha256(canonical).hexdigest()

    return {
        "present": True,
        "file_name": file_name,
        "input_raw_sha256": input_raw_sha256,
        "episode_count": len(episodes_out),
        "total_frames": len(action_records),
        "nan_inf_count": nan_inf_count,
        "invalid_samples": invalid_samples[:10],
        "matched_constant_dims": matched_constant_dims,
        "review_episode_indices": review_indices,
        "zero_variance_action_dims": zero_variance_action_dims,
        "zero_variance_state_dims": zero_variance_state_dims,
        "saturated_action_dims": saturated_action_dims,
        "discrete_gripper_dims": discrete_gripper_dims,
        "short_episode_indices": sorted(short_episode_indices),
        "quarantine_episode_indices": quarantine_episode_indices,
        "keep_episode_indices": keep_episode_indices,
        "calibration_drift": calibration_drift,
        "episodes": episodes_ranked,
        "lerobot_delete_command": lerobot_delete_command,
        "dataset_checks": dataset_checks,
        "curation_sha256": curation_sha256,
    }


def export_clean_curated_jsonl(
    clean_frames: list[dict[str, Any]],
    quarantine_episode_indices: list[int],
) -> str:
    """Filter out quarantined episodes and emit sanitized clean JSONL ready for training."""
    drop_set = set(quarantine_episode_indices)
    lines: list[str] = []
    for fr in clean_frames:
        ep_raw = fr.get("episode_index")
        ep_idx = int(ep_raw) if _is_finite_num(ep_raw) else 0
        if ep_idx in drop_set:
            continue
        lines.append(json.dumps(fr, separators=(",", ":"), ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""
