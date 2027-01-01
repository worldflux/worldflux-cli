"""Unit & CLI integration tests for LeRobot field-validated dataset checks (LR01-LR08)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from worldflux_cli import audit_lerobot_dataset_checks
from worldflux_cli.cli import main
from worldflux_cli.sim_check import parse_sim_artifact


def _make_episode_frames(
    ep_idx: int,
    *,
    n_frames: int = 20,
    hz: float = 20.0,
    offset: float = 0.0,
    gripper_seq: list[float] | None = None,
    scale_action: float = 1.0,
    sign_action: float = 1.0,
    drop_frame_at: int | None = None,
    time_gap_at: int | None = None,
    extra_fn=None,
) -> list[dict]:
    frames: list[dict] = []
    dt = 1.0 / hz
    ts = ep_idx * 10.0
    fi = 0
    for i in range(n_frames):
        if time_gap_at is not None and i == time_gap_at:
            ts += dt * 5.0
        elif i > 0:
            ts += dt
        if drop_frame_at is not None and i == drop_frame_at:
            fi += 2
        elif i > 0:
            fi += 1
        j0 = round(offset + 0.3 * math.sin(0.25 * i), 4)
        j1 = round(0.2 * math.cos(0.2 * i), 4)
        j2 = round(0.05 * i * 0.2, 4)
        j3 = round(0.1 * math.sin(0.15 * i), 4)
        j4 = 0.1
        if gripper_seq is not None and i < len(gripper_seq):
            g = gripper_seq[i]
        else:
            g = 0.0 if i < (n_frames // 2) else 1.0
        st = [j0, j1, j2, j3, j4, g]
        act = [round(sign_action * scale_action * x, 4) for x in st[:5]] + [g]
        row: dict = {
            "episode_index": ep_idx,
            "frame_index": fi,
            "timestamp": round(ts, 6),
            "action": act,
            "observation.state": st,
        }
        if extra_fn is not None:
            extra_fn(row, i)
        frames.append(row)
    return frames


def _write_jsonl(path: Path, frames: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8")


def test_lr01_fps_metadata_mismatch_and_pass(tmp_path: Path) -> None:
    frames = _make_episode_frames(0, n_frames=20, hz=20.0)
    (tmp_path / "meta").mkdir(parents=True)
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 10}), encoding="utf-8")
    res_bad = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, check_video=False)
    lr01 = [f for f in res_bad["findings"] if f["code"] == "LR01"]
    assert lr01 and lr01[0]["severity"] == "ERROR"
    assert abs(res_bad["measured_hz"] - 20.0) < 0.5

    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 20}), encoding="utf-8")
    res_ok = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, check_video=False)
    assert not any(f["code"] == "LR01" for f in res_ok["findings"])


def test_lr02_norm_stats_test_leakage_vs_train_only(tmp_path: Path) -> None:
    frames: list[dict] = []
    for ep in range(4):
        frames.extend(_make_episode_frames(ep, n_frames=16, offset=0.1 * ep))
    # Eval episode 4 has a clear extreme value on action[0]
    eval_frames = _make_episode_frames(4, n_frames=16, offset=5.0)
    frames.extend(eval_frames)

    train_a = [r["action"] for r in frames if r["episode_index"] < 4]
    all_a = [r["action"] for r in frames]

    def _stats_for(vecs: list[list[float]]) -> dict:
        d_n = len(vecs[0])
        return {
            "action": {
                "min": [min(v[d] for v in vecs) for d in range(d_n)],
                "max": [max(v[d] for v in vecs) for d in range(d_n)],
                "mean": [sum(v[d] for v in vecs) / len(vecs) for d in range(d_n)],
            }
        }

    (tmp_path / "meta").mkdir(parents=True)
    # Leaked stats computed across train + eval
    (tmp_path / "meta" / "stats.json").write_text(json.dumps(_stats_for(all_a)), encoding="utf-8")
    res_leak = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, eval_episodes={4}, check_video=False)
    lr02_bad = [f for f in res_leak["findings"] if f["code"] == "LR02"]
    assert lr02_bad and lr02_bad[0]["severity"] == "ERROR"
    assert lr02_bad[0]["metrics"]["subtype"] == "norm_stats_test_leakage"

    # Clean train-only stats
    (tmp_path / "meta" / "stats.json").write_text(json.dumps(_stats_for(train_a)), encoding="utf-8")
    res_clean = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, eval_episodes={4}, check_video=False)
    assert not any(
        f["code"] == "LR02" and f["metrics"].get("subtype") == "norm_stats_test_leakage"
        for f in res_clean["findings"]
    )


def test_lr03_early_ending_gripper_quarantined() -> None:
    frames: list[dict] = []
    for ep in range(4):
        frames.extend(_make_episode_frames(ep, n_frames=20, offset=0.1 * ep))
    # Episode 4 ends early with no gripper transition (20% of dataset)
    frames.extend(_make_episode_frames(4, n_frames=6, gripper_seq=[0.0] * 6))

    res = audit_lerobot_dataset_checks(frames, check_video=False)
    lr03 = [f for f in res["findings"] if f["code"] == "LR03"]
    assert lr03 and lr03[0]["severity"] == "ERROR"
    assert "early_ending_gripper" in res["extra_quarantine_reasons"][4]


def test_lr04_gripper_chatter_quarantined() -> None:
    frames: list[dict] = []
    for ep in range(3):
        frames.extend(_make_episode_frames(ep, n_frames=20, offset=0.1 * ep))
    chatter_seq = [0.0 if i % 2 == 0 else 1.0 for i in range(20)]
    frames.extend(_make_episode_frames(3, n_frames=20, gripper_seq=chatter_seq))

    res = audit_lerobot_dataset_checks(frames, check_video=False)
    lr04 = [f for f in res["findings"] if f["code"] == "LR04"]
    assert lr04 and lr04[0]["severity"] == "ERROR"
    assert "gripper_chatter" in res["extra_quarantine_reasons"][3]
    assert lr04[0]["examples"][0]["episode_index"] == 3


def test_lr05_frame_drop_and_timestamp_gap_exact_index() -> None:
    frames = _make_episode_frames(0, n_frames=20, drop_frame_at=7, time_gap_at=12)
    res = audit_lerobot_dataset_checks(frames, check_video=False)
    lr05 = [f for f in res["findings"] if f["code"] == "LR05"]
    assert lr05 and lr05[0]["severity"] == "ERROR"
    assert "frame_drop_gap" in res["extra_quarantine_reasons"][0]
    assert lr05[0]["metrics"]["frame_index_skip_count"] == 1
    assert lr05[0]["metrics"]["timestamp_gap_count"] == 1
    reported_frames = {ex["frame_index"] for ex in lr05[0]["examples"]}
    assert 8 in reported_frames  # skipped from 6 -> 8


def test_lr06_unit_mismatch_sign_inversion_and_urdf_limits() -> None:
    # rad vs deg scale mismatch + inverted kinematics sign
    bad_frames = _make_episode_frames(0, n_frames=20, scale_action=57.2958, sign_action=-1.0)
    res = audit_lerobot_dataset_checks(bad_frames, check_video=False)
    subtypes = {f["metrics"].get("subtype") for f in res["findings"] if f["code"] == "LR06"}
    assert "unit_scale_mismatch" in subtypes
    assert "inverted_kinematics_sign" in subtypes

    # URDF joint limit breach on SO-101-style arm
    urdf_xml = """<robot name="so101">
      <joint name="shoulder_pan" type="revolute">
        <limit lower="-1.5" upper="1.5" velocity="2.0" effort="5.0"/>
      </joint>
      <joint name="shoulder_lift" type="revolute">
        <limit lower="-1.5" upper="1.5" velocity="2.0" effort="5.0"/>
      </joint>
    </robot>"""
    urdf_art = parse_sim_artifact(text=urdf_xml, file_name="so101.urdf")
    assert len(urdf_art["joint_limits"]) == 2
    assert urdf_art["joint_limits"][0]["upper"] == 1.5

    breach_frames = _make_episode_frames(0, n_frames=10, offset=2.0)  # action[0] > 1.5
    res_u = audit_lerobot_dataset_checks(breach_frames, urdf_artifact=urdf_art, check_video=False)
    urdf_findings = [
        f for f in res_u["findings"]
        if f["code"] == "LR06" and f["metrics"].get("subtype") == "urdf_joint_limit_violation"
    ]
    assert urdf_findings and urdf_findings[0]["severity"] == "ERROR"
    assert urdf_findings[0]["metrics"]["worst_joint"] == "shoulder_pan"
    assert "urdf_joint_limit_violation" in res_u["extra_quarantine_reasons"][0]


def test_lr07_low_path_spread_and_near_duplicates_warn_only() -> None:
    frames: list[dict] = []
    # 4 nearly identical episodes with identical start
    for ep in range(4):
        frames.extend(_make_episode_frames(ep, n_frames=16, offset=0.0))
    res = audit_lerobot_dataset_checks(frames, check_video=False)
    lr07 = [f for f in res["findings"] if f["code"] == "LR07"]
    assert lr07 and lr07[0]["severity"] == "WARN"
    assert lr07[0]["metrics"]["near_duplicate_pair_count"] >= 1
    assert not res["extra_quarantine_reasons"]


def test_lr08_telemetry_and_ffmpeg_black_video_and_fallback(tmp_path: Path, monkeypatch) -> None:
    # 1. Pure-Python telemetry fallback
    def _annotate(row: dict, i: int) -> None:
        if i == 3:
            row["frame_luma_mean"] = 0.5
        row["camera_timestamps"] = {"front": row["timestamp"], "wrist": row["timestamp"] + (0.25 if i == 5 else 0.01)}

    frames = _make_episode_frames(0, n_frames=12, extra_fn=_annotate)
    res_tel = audit_lerobot_dataset_checks(frames, check_video=False)
    lr08_tel = [f for f in res_tel["findings"] if f["code"] == "LR08"]
    assert lr08_tel and lr08_tel[0]["severity"] == "ERROR"
    assert lr08_tel[0]["metrics"]["black_frame_count"] == 1
    assert lr08_tel[0]["metrics"]["camera_skew_count"] == 1
    assert res_tel["video_check_status"] == "CHECKED_TELEMETRY_ONLY"

    # 2. Local video directory check with real ffmpeg when available
    vid_dir = tmp_path / "videos" / "cam_front"
    vid_dir.mkdir(parents=True)
    mp4_path = vid_dir / "episode_000000.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        gen = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=1:r=10",
                "-c:v",
                "mpeg4",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert gen.returncode == 0
        res_vid = audit_lerobot_dataset_checks(_make_episode_frames(0, n_frames=10, hz=10.0), dataset_dir=tmp_path, check_video=True)
        assert res_vid["video_check_status"] == "CHECKED_FFMPEG"
        assert res_vid["video_files_scanned"] == 1
        assert any(
            f["code"] == "LR08" and any(e["kind"] == "black_video_segment" for e in f["examples"])
            for f in res_vid["findings"]
        )
    else:
        mp4_path.write_bytes(b"\x00" * 64)

    # 3. Fail-transparent fallback when ffmpeg/ffprobe are unavailable
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    res_skip = audit_lerobot_dataset_checks(_make_episode_frames(0, n_frames=10, hz=10.0), dataset_dir=tmp_path, check_video=True)
    assert res_skip["video_check_status"] == "SKIPPED_NO_FFMPEG"
    assert any(f["code"] == "LR08" and f["severity"] == "WARN" for f in res_skip["findings"])


def test_wflux_curate_cli_end_to_end_field_checks(tmp_path: Path, capsys) -> None:
    ds_dir = tmp_path / "lerobot_ds"
    frames: list[dict] = []
    for ep in range(4):
        frames.extend(_make_episode_frames(ep, n_frames=20, hz=20.0, offset=0.1 * ep))
    frames.extend(_make_episode_frames(4, n_frames=20, hz=20.0, offset=2.5))
    _write_jsonl(ds_dir / "data" / "chunk-000" / "episode_000000.jsonl", frames)

    (ds_dir / "meta").mkdir(parents=True)
    (ds_dir / "meta" / "info.json").write_text(json.dumps({"fps": 10}), encoding="utf-8")

    all_a = [r["action"] for r in frames]
    stats = {
        "action": {
            "min": [min(v[d] for v in all_a) for d in range(6)],
            "max": [max(v[d] for v in all_a) for d in range(6)],
            "mean": [sum(v[d] for v in all_a) / len(all_a) for d in range(6)],
        }
    }
    (ds_dir / "meta" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")

    urdf_path = tmp_path / "arm.urdf"
    urdf_path.write_text(
        '<robot name="so101"><joint name="j0" type="revolute"><limit lower="-1.5" upper="1.5"/></joint></robot>',
        encoding="utf-8",
    )

    rc = main(
        [
            "curate",
            str(ds_dir),
            "--urdf",
            str(urdf_path),
            "--eval-episodes",
            "4",
            "--no-video",
            "--json",
            "--fail-on-issues",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    codes = {f["code"] for f in out["dataset_checks"]["findings"]}
    assert {"LR01", "LR02", "LR06"}.issubset(codes)
    assert 4 in out["quarantine_episode_indices"]
    assert out["dataset_checks"]["verdict"] == "FAIL"


def test_lerobot_v3_layout_skips_meta_and_supports_v21_episodes_stats(tmp_path: Path, capsys) -> None:
    from worldflux_cli.lerobot_audit import parse_episode_spec

    # parse_episode_spec OOM guard & invalid tokens
    with pytest.raises(ValueError, match="maximum expansion"):
        parse_episode_spec("0:1000000000")
    with pytest.raises(ValueError):
        parse_episode_spec("abc")
    with pytest.raises(ValueError):
        parse_episode_spec("5:2")
    assert parse_episode_spec("4:", max_episode_bound=6) == {4, 5}

    # Simulate LeRobot v3.0 meta/ clutter (should NOT crash _load_frames_from_path)
    ds_dir = tmp_path / "lerobot_v3"
    frames: list[dict] = []
    for ep in range(4):
        frames.extend(_make_episode_frames(ep, n_frames=16, hz=20.0, offset=0.1 * ep))
    frames.extend(_make_episode_frames(4, n_frames=16, hz=20.0, offset=4.0))
    _write_jsonl(ds_dir / "data" / "chunk-000" / "episode_000000.jsonl", frames)

    meta = ds_dir / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    # Non-telemetry parquet metadata file (must be skipped!)
    (meta / "episodes" / "chunk-000" / "file-000.parquet").write_bytes(b"PAR1fake_metaPAR1")
    (meta / "tasks.parquet").write_bytes(b"PAR1fake_tasksPAR1")
    (meta / "modality.json").write_text("{}", encoding="utf-8")
    (meta / "info.json").write_text(
        json.dumps(
            {
                "fps": 20,
                "splits": {"train": "0:4", "eval": "4:"},
                "features": {"action": {"names": ["j0", "j1", "j2", "j3", "j4", "gripper"]}},
            }
        ),
        encoding="utf-8",
    )

    # LeRobot v2.1 episodes_stats.jsonl with nested [[...]] wrapper containing eval episode 4 -> leakage!
    ep_stats_lines: list[str] = []
    for ep in range(5):
        ep_a = [r["action"] for r in frames if r["episode_index"] == ep]
        d_n = 6
        means = [sum(v[d] for v in ep_a) / len(ep_a) for d in range(d_n)]
        stds = [math.sqrt(sum((v[d] - means[d]) ** 2 for v in ep_a) / len(ep_a)) for d in range(d_n)]
        ep_stats_lines.append(
            json.dumps(
                {
                    "episode_index": ep,
                    "stats": {
                        "action": {
                            "min": [[min(v[d] for v in ep_a) for d in range(d_n)]],
                            "max": [[max(v[d] for v in ep_a) for d in range(d_n)]],
                            "mean": [means],
                            "std": [stds],
                            "count": [len(ep_a)],
                        }
                    },
                }
            )
        )
    (meta / "episodes_stats.jsonl").write_text("\n".join(ep_stats_lines) + "\n", encoding="utf-8")

    rc = main(["curate", str(ds_dir), "--no-video", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    lr02 = [f for f in out["dataset_checks"]["findings"] if f["code"] == "LR02"]
    assert lr02 and lr02[0]["metrics"]["subtype"] == "norm_stats_test_leakage"
    assert out["dataset_checks"]["detected_gripper_dims"] == [5]


def test_lr02_clean_train_only_stats_no_false_drift_warn(tmp_path: Path) -> None:
    frames: list[dict] = []
    for ep in range(4):
        frames.extend(_make_episode_frames(ep, n_frames=16, offset=0.1 * ep))
    # Eval episode has wider range, but stats.json is CLEAN train-only
    frames.extend(_make_episode_frames(4, n_frames=16, offset=5.0))
    tr_a = [r["action"] for r in frames if r["episode_index"] < 4]
    d_n = 6
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "stats.json").write_text(
        json.dumps(
            {
                "action": {
                    "min": [min(v[d] for v in tr_a) for d in range(d_n)],
                    "max": [max(v[d] for v in tr_a) for d in range(d_n)],
                    "mean": [sum(v[d] for v in tr_a) / len(tr_a) for d in range(d_n)],
                }
            }
        ),
        encoding="utf-8",
    )
    res = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, eval_episodes={4}, check_video=False)
    assert not any(f["code"] == "LR02" for f in res["findings"])


def test_lr06_urdf_ros2_control_dedup_name_mapping_velocity_and_delta_mode(tmp_path: Path) -> None:
    urdf_xml = """<robot name="arm" xmlns="http://www.ros.org/wiki/urdf">
      <joint name="joint_a" type="revolute"><limit lower="-1.5" upper="1.5" velocity="1.0" effort="5.0"/></joint>
      <joint name="joint_b" type="revolute"><limit lower="-1.5" upper="1.5" velocity="1.0" effort="5.0"/></joint>
      <joint name="passive_mimic" type="revolute"><limit lower="-1.0" upper="1.0"/><mimic joint="joint_a"/></joint>
      <ros2_control name="hw"><joint name="joint_a"/><joint name="joint_b"/></ros2_control>
      <transmission name="t0"><joint name="joint_a"/></transmission>
    </robot>"""
    art = parse_sim_artifact(text=urdf_xml, file_name="arm.urdf")
    assert art["joints"] == ["joint_a", "joint_b"]  # No duplicate ros2_control/transmission/mimic!

    # Reversed action order mapped via info.json features.action.names + velocity breach
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(
        json.dumps({"fps": 10, "features": {"action": {"names": ["joint_b", "joint_a"]}}}),
        encoding="utf-8",
    )
    frames = [
        {"episode_index": 0, "frame_index": i, "timestamp": round(i * 0.1, 3), "action": [0.0, 0.5 if i >= 2 else 0.0], "observation.state": [0.0, 0.0]}
        for i in range(6)
    ]
    res = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, urdf_artifact=art, check_video=False)
    lr06 = [f for f in res["findings"] if f["code"] == "LR06" and f["metrics"].get("subtype") == "urdf_joint_limit_violation"]
    assert lr06 and lr06[0]["metrics"]["velocity_violation_count"] >= 1
    assert lr06[0]["metrics"]["worst_joint"] == "joint_a"

    # Delta-action controller should NOT false-positive unit_scale_mismatch or inverted_kinematics_sign
    delta_frames = []
    pos = 0.0
    for i in range(20):
        cmd_delta = 0.04 if i % 4 < 2 else -0.04
        delta_frames.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": round(i * 0.05, 4),
                "action": [cmd_delta],
                "observation.state": [round(pos, 5)],
            }
        )
        pos += cmd_delta
    res_delta = audit_lerobot_dataset_checks(delta_frames, check_video=False)
    assert res_delta["action_space"] == "delta"
    assert not any(f["code"] == "LR06" for f in res_delta["findings"])


def test_lr07_home_pose_no_false_positive_and_nan_not_duplicate() -> None:
    # 6 healthy episodes all starting at identical home pose [0, 0, 0] and fanning out to diverse targets
    home_frames: list[dict] = []
    targets = [0.8, -0.7, 0.4, -0.3, 0.9, -0.5]
    for ep, tgt in enumerate(targets):
        for i in range(16):
            alpha = max(0.0, (i - 4) / 11.0)
            v = round(tgt * alpha, 4)
            home_frames.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": round(ep * 5.0 + i * 0.05, 4),
                    "action": [v, round(0.2 * alpha * (1 if ep % 2 else -1), 4), 0.1 * alpha],
                }
            )
    res_home = audit_lerobot_dataset_checks(home_frames, check_video=False)
    assert not any(f["code"] == "LR07" for f in res_home["findings"])

    # 4 episodes full of NaN must NOT be flagged as near-duplicate trajectories
    nan_frames = [
        {"episode_index": ep, "frame_index": i, "timestamp": round(ep * 5.0 + i * 0.05, 4), "action": [float("nan"), float("nan")]}
        for ep in range(4)
        for i in range(10)
    ]
    res_nan = audit_lerobot_dataset_checks(nan_frames, check_video=False)
    assert not any(f["code"] == "LR07" for f in res_nan["findings"])


def test_lr08_corrupt_mp4_and_repo_id_shell_quoting(tmp_path: Path) -> None:
    from worldflux_cli.curation import curate_frames

    # Corrupt 64-byte MP4 must NOT silently pass when ffmpeg exists!
    vid_dir = tmp_path / "videos" / "cam_front"
    vid_dir.mkdir(parents=True)
    (vid_dir / "episode_000000.mp4").write_bytes(b"\xde\xad\xbe\xef" * 16)
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        res = audit_lerobot_dataset_checks(_make_episode_frames(0, n_frames=10, hz=10.0), dataset_dir=tmp_path, check_video=True)
        assert any(
            f["code"] == "LR08" and f["severity"] == "ERROR" and any(e["kind"] == "video_decode_error" for e in f["examples"])
            for f in res["findings"]
        )
        assert "video_quality_issue" in res["extra_quarantine_reasons"][0]

    # repo_id shell injection must be shell-quoted
    cur = curate_frames(
        _make_episode_frames(0, n_frames=4),
        file_name="ep.jsonl",
        repo_id="org/ds; rm -rf /",
        chunk_size=16,
        check_video=False,
    )
    assert "'org/ds; rm -rf /'" in cur["lerobot_delete_command"]


def test_unrepresentable_integer_in_trajectory_and_statistics():
    from worldflux_cli.curation import curate_frames
    from worldflux_cli.lerobot_episode_stats import EpisodeStatistics

    frames = [{"episode_index": 0, "frame_index": 0, "action": [10**500]}]
    result = curate_frames(frames, file_name="example")
    assert result["nan_inf_count"] == 1
    assert result["invalid_samples"][0]["dimensions"] == [0]
    stats = EpisodeStatistics(rows=1)
    fields = {f"stats/action/{k}": [1] for k in ("count", "min", "max", "mean", "std")}
    stats.observe(fields, frames, (0, 1), 0, 0)
    assert stats.skipped == {"missing_or_invalid_frames": 1}
    frames[0]["action"] = [1]
    fields["stats/action/std"] = [-1]
    stats.observe(fields, frames, (0, 1), 0, 0)
    assert stats.skipped["invalid_std"] == 1
    assert not stats.constant_axes


@pytest.mark.parametrize("name", ["info.json", "stats.json", "episodes_stats.jsonl"])
def test_invalid_or_excessive_metadata_prevents_complete_scan(tmp_path, name, monkeypatch):
    from worldflux_cli import lerobot_audit as lr

    path = tmp_path / name
    frames = _make_episode_frames(0)
    for text, limit in [("[" * 2000 + "]" * 2000, 5000), ('{"ignored":true}', 4)]:
        monkeypatch.setattr(lr, "_MAX_JSON_META_BYTES", limit)
        path.write_text(text, encoding="utf-8")
        checks = audit_lerobot_dataset_checks(frames, dataset_dir=tmp_path, check_video=False)
        assert checks["incomplete"] and not checks["passed"]
        assert checks["episode_layout"]["issues"]["metadata_unreadable"] == 1


def test_partial_v21_aggregate_does_not_hide_invalid_metadata(tmp_path):
    valid = {"stats": {"action": {"count": 1, "min": [0], "max": [1], "mean": [0.5]}}}
    (tmp_path / "episodes_stats.jsonl").write_text(json.dumps(valid) + "\n{", encoding="utf-8")
    checks = audit_lerobot_dataset_checks(_make_episode_frames(0), dataset_dir=tmp_path)
    assert checks["episode_layout"]["issues"] == {"metadata_unreadable": 1}


def test_episode_list_and_frame_rate_limits():
    from worldflux_cli.lerobot_audit import parse_episode_spec, _parse_r_frame_rate

    assert parse_episode_spec("0,0,1", max_expanded=2) == {0, 1}
    with pytest.raises(ValueError, match="maximum expansion"):
        parse_episode_spec("0:2,2", max_expanded=2)
    for value in ("-2/1", "0/1", "1/0", "1/inf", "nan/1"):
        assert _parse_r_frame_rate(value) is None
    assert _parse_r_frame_rate("30000/1001") == pytest.approx(29.97003)


def test_named_joints_match_reordered_columns_and_skip_ambiguous_names():
    from worldflux_cli.lerobot_audit import _named_joint_signals

    rows = [
        dict(ep=0, fi=i, row_idx=i, action=[i, i], state=[i, 0],
             valid_a=[True, True], valid_s=[True, True]) for i in range(16)
    ]
    frozen, _ = _named_joint_signals([rows], ["x", "y"], ["y", "x"], [0, 1])
    assert [(item["joint"], item["dim"]) for item in frozen] == [("x", 1)]
    for action, state in [(["x", "x"], ["y", "x"]), (["x", "y"], ["x", "x"])]:
        assert _named_joint_signals([rows], action, state, [0, 1]) == ([], [])


@pytest.mark.parametrize("pipe", ["stdout", "stderr"])
def test_media_probe_terminates_on_excess_output(monkeypatch, pipe):
    from worldflux_cli import lerobot_audit as lr

    monkeypatch.setattr(lr, "_MAX_STDERR_BYTES", 1024)
    script = f"import sys, time; sys.{pipe}.buffer.write(b'x' * 200000); time.sleep(20)"
    with pytest.raises(OSError, match="output limit"):
        lr._run_subprocess_bounded([sys.executable, "-c", script], timeout_s=3)


def test_media_probe_drains_both_pipes_and_reaps_on_timeout(monkeypatch):
    from worldflux_cli import lerobot_audit as lr

    monkeypatch.setattr(lr, "_MAX_STDERR_BYTES", 200000)
    script = "import sys; sys.stderr.buffer.write(b'x'*200000); sys.stdout.buffer.write(bytes([255]))"
    rc, out, err = lr._run_subprocess_bounded([sys.executable, "-c", script], timeout_s=3)
    assert rc == 0 and out == "\ufffd" and err == "x" * 200000
    with pytest.raises(subprocess.TimeoutExpired):
        lr._run_subprocess_bounded([sys.executable, "-c", "import time; time.sleep(20)"], timeout_s=0.1)
