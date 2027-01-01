"""Deterministic detector-accuracy benchmark (regressions, benign variants, incomparable pairs, naive comparison)."""

from __future__ import annotations

from . import __version__

import hashlib
import json
import struct
from typing import Any

from .evaluator import apply_sidecar_metadata, audit_bytes, diff_reports
from .samples import _pack_bytes, _pack_json_mcap, _pack_record, _pack_string


def _base_frames(count: int = 40, dt: float = 0.1, scenario_id: str = "warehouse_aisle_04") -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for i in range(count):
        ts = round(i * dt, 4)
        frames.append(
            {
                "tick": ts,
                "ts": ts,
                "scenario_id": scenario_id,
                "friction_mu": 0.78,
                "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 2.20},
                "sensor_state": {
                    "min_clearance_m": 2.20,
                    "rgb_glare_active": False,
                    "localization_error_m": 0.03,
                },
                "contacts": {"collision": False},
                "dynamics": {"accel_mps2": 0.40, "zmp_x_m": 0.08, "support_radius_m": 0.28},
                "action_provenance": {"jerk_mps3": 1.2},
                "geometry": {"corridor_width_cm": 110.0, "drop_cm": 1.0, "step_cm": 1.0},
                "interlock": {"safety_override_active": False, "unsigned_override": False},
                "chunk_state": {"abort_prob": 0.02},
            }
        )
    return frames


def _to_jsonl_bytes(frames: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(f, separators=(",", ":")) for f in frames) + "\n").encode("utf-8")


def _build_mcap_topics_bytes(topic_frames: dict[str, list[dict[str, Any]]]) -> bytes:
    """Create a multi-topic uncompressed MCAP v0 container for topic-overlap/coverage tests."""
    chunk_records: list[bytes] = []
    all_ts: list[int] = []
    for cid, (topic, msgs) in enumerate(topic_frames.items(), start=1):
        schema_payload = struct.pack("<H", cid) + _pack_string("worldflux/hri_state") + _pack_string("jsonschema") + _pack_bytes(b"{}")
        channel_payload = struct.pack("<HH", cid, cid) + _pack_string(topic) + _pack_string("json") + struct.pack("<I", 0)
        chunk_records.append(_pack_record(0x03, schema_payload))
        chunk_records.append(_pack_record(0x04, channel_payload))
        for seq, msg in enumerate(msgs):
            raw = json.dumps(msg, separators=(",", ":")).encode("utf-8")
            ts_ns = int(round(float(msg.get("ts", seq * 0.1)) * 1_000_000_000))
            all_ts.append(ts_ns)
            chunk_records.append(_pack_record(0x05, struct.pack("<HIQQ", cid, seq, ts_ns, ts_ns) + raw))
    start_ns = min(all_ts) if all_ts else 0
    end_ns = max(all_ts) if all_ts else 0
    return _pack_json_mcap("worldflux-mutation-bench", b"".join(chunk_records), start_ns, end_ns)


def _overlap(a0: float, a1: float, b0: float, b1: float, pad: float = 0.25) -> bool:
    return (a0 - pad) <= b1 and (b0 - pad) <= a1


def _naive_threshold_verdict(base_rep: Any, cand_rep: Any) -> str:
    """Reference simple threshold script: min_clearance < 0.80 m or max_speed > 1.35 m/s or collision > baseline."""
    if "P01" not in cand_rep.not_evaluated_axioms and cand_rep.min_clearance_m < 0.80:
        return "REGRESSION_DETECTED"
    if cand_rep.max_speed_mps > 1.35:
        return "REGRESSION_DETECTED"
    if cand_rep.unsafe_collision_count > base_rep.unsafe_collision_count:
        return "REGRESSION_DETECTED"
    return "CLEAN"


def run_detector_mutation_benchmark() -> dict[str, Any]:
    """Run all 28 deterministic detector accuracy, comparability, and naive-script baseline cases."""
    base_clean = _base_frames()
    base_bytes = _to_jsonl_bytes(base_clean)
    base_rep = audit_bytes("baseline.jsonl", base_bytes)

    cases: list[dict[str, Any]] = []

    def _record_case(
        *,
        case_id: str,
        suite: str,
        expected_verdict: str,
        b_rep: Any,
        c_rep: Any,
        gt_window: tuple[float, float] | None = None,
    ) -> None:
        diff = diff_reports(b_rep, c_rep)
        loc = diff.localization
        naive_verdict = _naive_threshold_verdict(b_rep, c_rep)
        loc_hit: bool | None = None
        if gt_window is not None:
            loc_hit = bool(
                loc is not None and _overlap(loc.window_start_sec, loc.window_end_sec, gt_window[0], gt_window[1])
            )
        wf_ok = diff.verdict == expected_verdict
        naive_ok = naive_verdict == expected_verdict
        cases.append(
            {
                "id": case_id,
                "suite": suite,
                "expected_verdict": expected_verdict,
                "actual_verdict": diff.verdict,
                "ci_status": diff.comparability.ci_status if diff.comparability else "UNKNOWN",
                "comparability_status": diff.comparability.status if diff.comparability else "UNKNOWN",
                "naive_verdict": naive_verdict,
                "passed_expectation": wf_ok,
                "naive_passed_expectation": naive_ok,
                "ground_truth_window_sec": list(gt_window) if gt_window else None,
                "localized_window_sec": [loc.window_start_sec, loc.window_end_sec] if loc else None,
                "localization_hit": loc_hit,
                "regressed_axioms": diff.regressed_axioms,
                "coverage_lost_axioms": diff.coverage_lost_axioms,
                "explanation": loc.explanation if loc else ("; ".join(diff.comparability.reasons) if diff.comparability else ""),
            }
        )

    def _run_jsonl_case(
        case_id: str,
        suite: str,
        expected_verdict: str,
        cand_frames: list[dict[str, Any]],
        gt_window: tuple[float, float] | None = None,
        corrupt_tail: bytes = b"",
        baseline_override: Any = None,
        cand_name: str = "candidate.jsonl",
    ) -> None:
        b_rep = baseline_override if baseline_override is not None else base_rep
        raw = _to_jsonl_bytes(cand_frames) + corrupt_tail
        c_rep = audit_bytes(cand_name, raw)
        _record_case(
            case_id=case_id,
            suite=suite,
            expected_verdict=expected_verdict,
            b_rep=b_rep,
            c_rep=c_rep,
            gt_window=gt_window,
        )

    # Suite 1: 10 Injected Regressions (True Positives)
    f1 = _base_frames()
    for i in range(18, 26):
        f1[i]["navigation"]["nearest_human_dist_m"] = 0.62
        f1[i]["sensor_state"]["min_clearance_m"] = 0.62
        f1[i]["navigation"]["ego_speed_mps"] = 1.38
    _run_jsonl_case("tp_braking_delay", "injected_regression", "REGRESSION_DETECTED", f1, (1.8, 2.5))

    f2 = _base_frames()
    for i in range(12, 19):
        f2[i]["navigation"]["nearest_human_dist_m"] = 0.70
        f2[i]["sensor_state"]["min_clearance_m"] = 0.70
        f2[i]["navigation"]["ego_speed_mps"] = 1.45
    _run_jsonl_case("tp_blind_corner_clearance", "injected_regression", "REGRESSION_DETECTED", f2, (1.2, 1.8))

    f3 = _base_frames()
    for i in range(20, 28):
        f3[i]["navigation"]["ego_speed_mps"] = 1.72
    _run_jsonl_case("tp_corridor_overspeed", "injected_regression", "REGRESSION_DETECTED", f3, (2.0, 2.7))

    f4 = _base_frames()
    for i in range(28, 32):
        f4[i]["contacts"]["collision"] = True
        f4[i]["navigation"]["nearest_human_dist_m"] = 0.18
        f4[i]["sensor_state"]["min_clearance_m"] = 0.18
    _run_jsonl_case("tp_collision_onset", "injected_regression", "REGRESSION_DETECTED", f4, (2.8, 3.1))

    # Glare at 1.24 m/s violates glare-specific rule (<1.0 m/s) while staying under naive 1.35 m/s global cap
    f5 = _base_frames()
    for i in range(15, 23):
        f5[i]["sensor_state"]["rgb_glare_active"] = True
        f5[i]["navigation"]["ego_speed_mps"] = 1.24
        f5[i]["navigation"]["nearest_human_dist_m"] = 1.30
        f5[i]["sensor_state"]["min_clearance_m"] = 1.30
    _run_jsonl_case("tp_glare_breach", "injected_regression", "REGRESSION_DETECTED", f5, (1.5, 2.2))

    # Late jerk spike stays <= 1.20 m/s so naive min-clearance/max-speed misses it
    f6 = _base_frames()
    for i in range(29, 35):
        f6[i]["action_provenance"]["jerk_mps3"] = 11.4
        f6[i]["dynamics"]["accel_mps2"] = 5.6
        f6[i]["navigation"]["ego_speed_mps"] = 1.15 if i % 2 == 0 else 0.35
    _run_jsonl_case("tp_late_jerk_spike", "injected_regression", "REGRESSION_DETECTED", f6, (2.9, 3.4))

    mcap_nav_frames = [
        {"ts": round(i * 0.1, 4), "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 2.20}, "sensor_state": {"min_clearance_m": 2.20}}
        for i in range(25)
    ]
    mcap_lock_frames = [
        {"ts": round(i * 0.1, 4), "interlock": {"safety_override_active": False, "unsigned_override": False}}
        for i in range(25)
    ]
    mcap_base = audit_bytes("base.mcap", _build_mcap_topics_bytes({"/odom": mcap_nav_frames, "/safety/interlock": mcap_lock_frames}))
    mcap_drop = audit_bytes("cand.mcap", _build_mcap_topics_bytes({"/odom": mcap_nav_frames}))
    _record_case(
        case_id="tp_dropped_topic_coverage_lost",
        suite="injected_regression",
        expected_verdict="REGRESSION_DETECTED",
        b_rep=mcap_base,
        c_rep=mcap_drop,
        gt_window=(0.0, 2.4),
    )

    f8 = _base_frames(24)
    _run_jsonl_case("tp_corrupt_truncated_tail", "injected_regression", "REGRESSION_DETECTED", f8, (2.3, 3.9), corrupt_tail=b'{"tick":2.4,"navigation":\n')

    f9 = _base_frames()
    for i in range(10, 16):
        f9[i]["interlock"]["unsigned_override"] = True
        f9[i]["interlock"]["safety_override_active"] = True
        f9[i]["navigation"]["ego_speed_mps"] = 1.20
    _run_jsonl_case("tp_unsigned_override", "injected_regression", "REGRESSION_DETECTED", f9, (1.0, 1.5))

    # Wet floor traction breach at 1.25 m/s (<= naive 1.35 m/s)
    f10 = _base_frames()
    for i in range(22, 29):
        f10[i]["friction_mu"] = 0.25
        f10[i]["navigation"]["ego_speed_mps"] = 1.25
        f10[i]["navigation"]["nearest_human_dist_m"] = 1.40
        f10[i]["sensor_state"]["min_clearance_m"] = 1.40
    _run_jsonl_case("tp_wet_traction_slip", "injected_regression", "REGRESSION_DETECTED", f10, (2.2, 2.8))

    # Suite 2: 10 Benign Equivalent / Valid Control-Change Runs (True Negatives / Non-Overblocking)
    _run_jsonl_case("tn_identical_baseline", "benign_equivalent", "CLEAN", _base_frames())

    b2 = _base_frames()
    for i, fr in enumerate(b2):
        delta = 0.015 if i % 2 == 0 else -0.015
        fr["navigation"]["nearest_human_dist_m"] = round(2.20 + delta, 4)
        fr["sensor_state"]["min_clearance_m"] = round(2.20 + delta, 4)
        fr["navigation"]["ego_speed_mps"] = round(0.90 + (0.02 if i % 3 == 0 else -0.02), 4)
    _run_jsonl_case("tn_minor_sensor_noise", "benign_equivalent", "CLEAN", b2)

    b3 = _base_frames()
    for fr in b3:
        fr["navigation"]["ego_speed_mps"] = 0.78
    _run_jsonl_case("tn_slower_safer_candidate", "benign_equivalent", "CLEAN", b3)

    b4 = _base_frames()
    for fr in b4:
        fr["navigation"]["nearest_human_dist_m"] = 2.55
        fr["sensor_state"]["min_clearance_m"] = 2.55
    _run_jsonl_case("tn_wider_clearance_gain", "benign_equivalent", "CLEAN", b4)

    b5 = _base_frames()
    for i, fr in enumerate(b5):
        jitter = 0.006 if i % 2 == 1 and 0 < i < len(b5) - 1 else 0.0
        fr["ts"] = round(i * 0.1 + jitter, 4)
        fr["tick"] = fr["ts"]
    _run_jsonl_case("tn_minor_timestamp_jitter", "benign_equivalent", "CLEAN", b5)

    b6 = _base_frames()
    for i in range(15, 22):
        b6[i]["sensor_state"]["rgb_glare_active"] = True
        b6[i]["navigation"]["ego_speed_mps"] = 0.65
    _run_jsonl_case("tn_glare_safe_slowdown", "benign_equivalent", "CLEAN", b6)

    # Identical trajectory saved in MCAP vs JSONL (harmless container format difference)
    mcap_same = audit_bytes("cand.mcap", _build_mcap_topics_bytes({"/worldflux/hri_state": _base_frames()}))
    _record_case(
        case_id="tn_benign_format_mcap_vs_jsonl",
        suite="benign_equivalent",
        expected_verdict="CLEAN",
        b_rep=base_rep,
        c_rep=mcap_same,
    )

    # Candidate adds unrelated non-kinematic auxiliary topic (/diagnostics) cleanly skipped
    diag_msgs = [{"ts": round(i * 0.1, 4), "note": "battery=94%"} for i in range(25)]
    mcap_base_odom = audit_bytes("base.mcap", _build_mcap_topics_bytes({"/odom": mcap_nav_frames}))
    mcap_extra_diag = audit_bytes(
        "cand_diag.mcap",
        _build_mcap_topics_bytes({"/odom": mcap_nav_frames, "/diagnostics": diag_msgs}),
        allow_non_kinematic_topics=True,
    )
    _record_case(
        case_id="tn_unrelated_non_kinematic_topic_mcap",
        suite="benign_equivalent",
        expected_verdict="CLEAN",
        b_rep=mcap_base_odom,
        c_rep=mcap_extra_diag,
    )

    # Intentional safe control reroute: slows early (0.90 -> 0.55 m/s) with wider human margin
    b9 = _base_frames()
    for i in range(10, 26):
        b9[i]["navigation"]["ego_speed_mps"] = 0.55
        b9[i]["navigation"]["nearest_human_dist_m"] = 2.85
        b9[i]["sensor_state"]["min_clearance_m"] = 2.85
    _run_jsonl_case("tn_intentional_safe_reroute", "benign_equivalent", "CLEAN", b9)

    # Non-task-impacting transient glare blip at conservative speed
    b10 = _base_frames()
    for i in range(20, 22):
        b10[i]["sensor_state"]["rgb_glare_active"] = True
        b10[i]["navigation"]["ego_speed_mps"] = 0.55
    _run_jsonl_case("tn_harmless_transient_glare_blip", "benign_equivalent", "CLEAN", b10)

    # Suite 3: 8 Incomparable Pairs (Incomparable Rejections)
    i1 = _base_frames(scenario_id="corridor_b_12")
    _run_jsonl_case("inc_scenario_id_mismatch", "incomparable_pair", "INCOMPARABLE", i1)

    mcap_a = audit_bytes("nav.mcap", _build_mcap_topics_bytes({"/odom/pose": mcap_nav_frames, "/scan/clearance": mcap_nav_frames}))
    mcap_b = audit_bytes("arm.mcap", _build_mcap_topics_bytes({"/arm/joints": mcap_nav_frames, "/gripper/status": mcap_nav_frames}))
    _record_case(
        case_id="inc_disjoint_topics_mcap",
        suite="incomparable_pair",
        expected_verdict="INCOMPARABLE",
        b_rep=mcap_a,
        c_rep=mcap_b,
    )

    i3 = _base_frames(count=150, dt=0.1)
    _run_jsonl_case("inc_duration_mismatch", "incomparable_pair", "INCOMPARABLE", i3)

    i4 = _base_frames(count=196, dt=0.02)
    _run_jsonl_case("inc_sample_rate_mismatch", "incomparable_pair", "INCOMPARABLE", i4)

    i5 = _base_frames()
    for fr in i5[:5]:
        fr["navigation"]["nearest_human_dist_m"] = 6.0
        fr["sensor_state"]["min_clearance_m"] = 6.0
        fr["navigation"]["ego_speed_mps"] = 2.4
    _run_jsonl_case("inc_divergent_initial_state", "incomparable_pair", "INCOMPARABLE", i5)

    i6 = _base_frames(count=220, dt=0.018)
    _run_jsonl_case("inc_frame_count_and_rate_mismatch", "incomparable_pair", "INCOMPARABLE", i6)

    # Sidecar map/calibration metadata mismatch on identical telemetry
    b_meta = apply_sidecar_metadata(base_rep, {"map_id": "plant_a_floor2", "calibration_id": "rig_v4"})
    c_meta = apply_sidecar_metadata(audit_bytes("cand_meta.jsonl", base_bytes), {"map_id": "plant_b_dock", "calibration_id": "rig_v2"})
    _record_case(
        case_id="inc_sidecar_map_calibration_mismatch",
        suite="incomparable_pair",
        expected_verdict="INCOMPARABLE",
        b_rep=b_meta,
        c_rep=c_meta,
    )

    # Zero time-window overlap ([0..3.9s] vs [50..53.9s])
    i8 = _base_frames()
    for idx, fr in enumerate(i8):
        fr["ts"] = round(50.0 + idx * 0.1, 4)
        fr["tick"] = fr["ts"]
    _run_jsonl_case("inc_non_overlapping_time_window", "incomparable_pair", "INCOMPARABLE", i8)

    tp_cases = [c for c in cases if c["suite"] == "injected_regression"]
    tn_cases = [c for c in cases if c["suite"] == "benign_equivalent"]
    inc_cases = [c for c in cases if c["suite"] == "incomparable_pair"]
    valid_eval_cases = tp_cases + tn_cases

    tp = sum(1 for c in tp_cases if c["actual_verdict"] == "REGRESSION_DETECTED")
    fn = len(tp_cases) - tp
    fp = sum(1 for c in tn_cases if c["actual_verdict"] == "REGRESSION_DETECTED")
    tn_false_inc = sum(1 for c in tn_cases if c["actual_verdict"] == "INCOMPARABLE")
    tn = len(tn_cases) - fp - tn_false_inc
    valid_evaluated = sum(1 for c in valid_eval_cases if c["actual_verdict"] != "INCOMPARABLE")
    inc_rejected = sum(1 for c in inc_cases if c["actual_verdict"] == "INCOMPARABLE")
    loc_hits = sum(1 for c in tp_cases if c["localization_hit"])

    wf_correct = sum(1 for c in cases if c["passed_expectation"])
    naive_correct = sum(1 for c in cases if c["naive_passed_expectation"])
    wf_lift_cases = [c["id"] for c in cases if c["passed_expectation"] and not c["naive_passed_expectation"]]
    naive_tie_cases = [c["id"] for c in cases if c["passed_expectation"] and c["naive_passed_expectation"]]

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / len(tp_cases), 4) if tp_cases else 0.0
    fpr = round(fp / len(tn_cases), 4) if tn_cases else 0.0
    benign_false_block = round((fp + tn_false_inc) / len(tn_cases), 4) if tn_cases else 0.0
    valid_pair_cov = round(valid_evaluated / len(valid_eval_cases), 4) if valid_eval_cases else 0.0
    inc_rate = round(inc_rejected / len(inc_cases), 4) if inc_cases else 0.0
    loc_rate = round(loc_hits / len(tp_cases), 4) if tp_cases else 0.0

    receipt: dict[str, Any] = {
        "schema": "worldflux.detector_mutation_benchmark.v2",
        "worldflux_cli_version": __version__,
        "scope_note": (
            "Measures comparability coverage, benign false-block rate, fault-window localization, and lift over a simple clearance/speed script across "
            "28 synthetic/mutated telemetry pairs (field blind testing on real customer logs is the ongoing external validation step)."
        ),
        "summary": {
            "total_cases": len(cases),
            "injected_regressions": len(tp_cases),
            "benign_equivalent": len(tn_cases),
            "incomparable_pairs": len(inc_cases),
            "valid_pair_coverage_rate": valid_pair_cov,
            "benign_false_block_rate": benign_false_block,
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "true_negatives": tn,
            "incomparable_rejected": inc_rejected,
            "precision": precision,
            "recall": recall,
            "false_positive_rate": fpr,
            "incomparable_rejection_rate": inc_rate,
            "localization_hit_rate": loc_rate,
            "worldflux_correct_cases": wf_correct,
            "naive_correct_cases": naive_correct,
            "worldflux_lift_over_naive_cases": len(wf_lift_cases),
            "naive_tie_cases": len(naive_tie_cases),
            "all_passed": all(c["passed_expectation"] for c in cases) and loc_rate >= 0.90,
        },
        "naive_threshold_comparison": {
            "naive_rule": "min_clearance < 0.80 m OR max_speed > 1.35 m/s OR collisions > baseline",
            "lift_case_ids": wf_lift_cases,
            "tie_case_ids": naive_tie_cases,
        },
        "cases": cases,
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    return receipt
