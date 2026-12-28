"""Regression and fail-closed control tests for v3.0.1 real-world robotics drill fixes (Round 2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import pytest

from worldflux_cli import cli, mcap_parser, mcp_server, sim_check
from worldflux_cli.chunk_audit import audit_action_chunks
from worldflux_cli.curation import curate_frames


def _cdr_twist(vx: float = 0.5, vy: float = 0.0, az: float = 0.0) -> bytes:
    return b"\x00\x01\x00\x00" + struct.pack("<6d", vx, vy, 0.0, 0.0, 0.0, az)


def _cdr_twist_stamped(sec: int, nsec: int, vx: float = 0.4) -> bytes:
    hdr = struct.pack("<iII", sec, nsec, 1) + b"\x00\x00\x00\x00"
    pad = b"\x00" * ((8 - (len(hdr) % 8)) % 8)
    return b"\x00\x01\x00\x00" + hdr + pad + struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.0)


def _ros_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    return struct.pack("<I", len(raw)) + raw


def _pad(buf: bytes, align: int) -> bytes:
    rem = len(buf) % align
    return buf if rem == 0 else buf + b"\x00" * (align - rem)


def _cdr_header(sec: int, nsec: int, frame_id: str = "") -> bytes:
    return struct.pack("<iI", sec, nsec) + _ros_str(frame_id)


def _cdr_pose_stamped(sec: int = 1, nsec: int = 0, frame_id: str = "") -> bytes:
    hdr = _cdr_header(sec, nsec, frame_id)
    hdr = _pad(hdr, 8)
    return b"\x00\x01\x00\x00" + hdr + struct.pack("<7d", 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _cdr_pose_cov_stamped(sec: int = 1, nsec: int = 0, frame_id: str = "") -> bytes:
    return _cdr_pose_stamped(sec, nsec, frame_id) + struct.pack("<36d", *([0.0] * 36))


def _cdr_path(num_poses: int = 0, frame_id: str = "", pose_frame_id: str = "") -> bytes:
    body = _cdr_header(1, 0, frame_id)
    body = _pad(body, 4) + struct.pack("<I", num_poses)
    for i in range(num_poses):
        body = _pad(body, 4) + _cdr_header(1, i * 1000, pose_frame_id)
        body = _pad(body, 8) + struct.pack("<7d", float(i), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    return b"\x00\x01\x00\x00" + body


def _cdr_joint_state(sec: int, nsec: int, positions: list[float], frame_id: str = "") -> bytes:
    body = _cdr_header(sec, nsec, frame_id)
    body = _pad(body, 4) + struct.pack("<I", len(positions))
    for i in range(len(positions)):
        body = _pad(body, 4) + _ros_str(f"j{i}")
    body = _pad(body, 4) + struct.pack("<I", len(positions))
    body = _pad(body, 8) + struct.pack(f"<{len(positions)}d", *positions)
    body = _pad(body, 4) + struct.pack("<I", 0)  # velocities
    body = _pad(body, 4) + struct.pack("<I", 0)  # efforts
    return b"\x00\x01\x00\x00" + body


def _cdr_laserscan(sec: int, nsec: int, ranges: list[float]) -> bytes:
    body = _cdr_header(sec, nsec, "laser")
    body = _pad(body, 4) + struct.pack("<7f", -1.0, 1.0, 0.1, 0.0, 0.0, 0.1, 10.0)
    body += struct.pack("<I", len(ranges))
    body += struct.pack(f"<{len(ranges)}f", *ranges)
    return b"\x00\x01\x00\x00" + body


def _mcap_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _mcap_rec(op: int, payload: bytes) -> bytes:
    return struct.pack("<BQ", op, len(payload)) + payload


def _build_mcap(
    schemas: list[tuple[int, str, str]],
    channels: list[tuple[int, int, str, str]],
    messages: list[tuple[int, int, int, int, bytes]],
) -> bytes:
    magic = b"\x89MCAP0\r\n"
    data = bytearray()
    data += _mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("wflux-test"))
    schema_recs = bytearray()
    for sid, sname, enc in schemas:
        sr = _mcap_rec(0x03, struct.pack("<H", sid) + _mcap_str(sname) + _mcap_str(enc) + _mcap_str(""))
        data += sr
        schema_recs += sr
    chan_recs = bytearray()
    for cid, sid, topic, enc in channels:
        cr = _mcap_rec(0x04, struct.pack("<HH", cid, sid) + _mcap_str(topic) + _mcap_str(enc) + struct.pack("<I", 0))
        data += cr
        chan_recs += cr
    for cid, seq, log_ns, pub_ns, payload in messages:
        data += _mcap_rec(0x05, struct.pack("<HIQQ", cid, seq, log_ns, pub_ns) + payload)
    data += _mcap_rec(0x0F, struct.pack("<I", 0))  # OP_DATA_END (data_section_crc=0)
    summary_start = len(magic) + len(data)
    summary = bytearray()
    summary += schema_recs
    summary += chan_recs
    summary_offset_start = 0
    footer = _mcap_rec(0x02, struct.pack("<QQI", summary_start, summary_offset_start, 0))  # OP_FOOTER
    return magic + bytes(data) + bytes(summary) + footer + magic


def _build_db3(
    tmp_path: Path,
    topics: list[tuple[int, str, str, str]],
    messages: list[tuple[int, int, bytes]],
) -> bytes:
    import sqlite3

    p = tmp_path / "test.db3"
    conn = sqlite3.connect(str(p))
    conn.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT)")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
    conn.executemany("INSERT INTO topics VALUES (?, ?, ?, ?)", topics)
    conn.executemany("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", messages)
    conn.commit()
    conn.close()
    return p.read_bytes()


def _ros1_hdr(fields: dict[bytes, bytes]) -> bytes:
    out = bytearray()
    for k, v in fields.items():
        entry = k + b"=" + v
        out += struct.pack("<I", len(entry)) + entry
    return struct.pack("<I", len(out)) + bytes(out)


def _ros1_rec(fields: dict[bytes, bytes], data: bytes) -> bytes:
    return _ros1_hdr(fields) + struct.pack("<I", len(data)) + data


def _ros1_joint_state(sec: int, nsec: int, positions: list[float]) -> bytes:
    out = bytearray(struct.pack("<III", 1, sec, nsec))
    out += struct.pack("<I", 0)  # frame_id ""
    out += struct.pack("<I", len(positions))
    for i in range(len(positions)):
        nm = f"j{i}".encode("utf-8")
        out += struct.pack("<I", len(nm)) + nm
    out += struct.pack("<I", len(positions)) + struct.pack(f"<{len(positions)}d", *positions)
    out += struct.pack("<I", 0)  # vel
    return bytes(out)


def _build_ros1_bag(
    conns: list[tuple[int, str, str]],
    messages: list[tuple[int, int, int, bytes]],
) -> bytes:
    out = bytearray(b"#ROSBAG V2.0\n")
    for cid, topic, mtype in conns:
        inner = _ros1_hdr({b"type": mtype.encode("utf-8")})[4:]  # inner header fields without outer length
        out += _ros1_rec({b"op": b"\x07", b"conn": struct.pack("<I", cid), b"topic": topic.encode("utf-8")}, inner)
    for cid, sec, nsec, payload in messages:
        out += _ros1_rec({b"op": b"\x02", b"conn": struct.pack("<I", cid), b"time": struct.pack("<II", sec, nsec)}, payload)
    return bytes(out)


def test_b1_new1_new2_aux_cdr_path_frame_id_truncation_nanosec_and_runtime_audit(tmp_path: Path) -> None:
    # NEW-1: Non-empty frame_id ("odom") MUST validate cleanly for empty and populated Path!
    for payload in (
        _cdr_pose_stamped(frame_id="odom"),
        _cdr_pose_cov_stamped(frame_id="odom"),
        _cdr_path(0, frame_id="odom"),
        _cdr_path(2, frame_id="odom", pose_frame_id="base_link"),
    ):
        schema = (
            "nav_msgs/msg/Path" if payload == _cdr_path(0, frame_id="odom") or payload == _cdr_path(2, frame_id="odom", pose_frame_id="base_link")
            else ("geometry_msgs/msg/PoseWithCovarianceStamped" if len(payload) > 100 else "geometry_msgs/msg/PoseStamped")
        )
        assert mcap_parser._validate_aux_ros2_cdr(schema, payload) is True

    # B1: Truncating last 8 bytes of a 1-pose Path MUST fail validation!
    valid_path_1 = _cdr_path(1, frame_id="odom", pose_frame_id="base_link")
    assert mcap_parser._validate_aux_ros2_cdr("nav_msgs/msg/Path", valid_path_1) is True
    trunc_path_1 = valid_path_1[:-8]
    assert mcap_parser._validate_aux_ros2_cdr("nav_msgs/msg/Path", trunc_path_1) is False

    # B1: nanosec >= 1_000_000_000 MUST fail validation!
    assert mcap_parser._validate_aux_ros2_cdr("geometry_msgs/msg/PoseStamped", _cdr_pose_stamped(1, 1_000_000_000)) is False
    assert mcap_parser._validate_aux_ros2_cdr("nav_msgs/msg/Path", _cdr_path(0, frame_id="")) is True

    # B1 end-to-end DB3 & MCAP: truncated Path + valid JointState MUST stay undecoded (partial / exit 1).
    js = _cdr_joint_state(1, 0, [0.1, 0.2])
    mcap_bad = _build_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg"), (2, "nav_msgs/msg/Path", "ros2msg")],
        [(1, 1, "/joint_states", "cdr"), (2, 2, "/plan", "cdr")],
        [(1, 0, 1_000_000_000, 1_000_000_000, js), (2, 0, 1_000_000_000, 1_000_000_000, trunc_path_1)],
    )
    parsed_bad = mcap_parser.parse_container_bytes(mcap_bad, allow_non_kinematic_topics=True)
    assert parsed_bad.undecoded_message_count == 1
    db3_bad = _build_db3(
        tmp_path,
        [(1, "/joint_states", "sensor_msgs/msg/JointState", "cdr"), (2, "/plan", "nav_msgs/msg/Path", "cdr")],
        [(1, 1_000_000_000, js), (2, 1_000_000_000, trunc_path_1)],
    )
    parsed_db3_bad = mcap_parser.parse_container_bytes(db3_bad, allow_non_kinematic_topics=True)
    assert parsed_db3_bad.undecoded_message_count == 1

    # NEW-2 & N1: Valid Path with sequence gaps ignored under --ignore-non-kinematic MUST NOT fail runtime-audit!
    tw0 = _cdr_twist_stamped(1, 0, 0.5)
    tw1 = _cdr_twist_stamped(1, 100_000_000, 0.5)
    p_ok = _cdr_path(1, frame_id="odom", pose_frame_id="base_link")
    mcap_ok = _build_mcap(
        [(1, "geometry_msgs/msg/TwistStamped", "ros2msg"), (2, "nav_msgs/msg/Path", "ros2msg")],
        [(1, 1, "/odom_vel", "cdr"), (2, 2, "/plan", "cdr")],
        [
            (1, 0, 1_000_000_000, 1_000_000_000, tw0),
            (2, 0, 1_000_000_000, 1_000_000_000, p_ok),
            (1, 1, 1_100_000_000, 1_100_000_000, tw1),
            (2, 10, 5_000_000_000, 5_000_000_000, p_ok),  # huge seq + time gap on excluded Path
        ],
    )
    mcap_ok_path = tmp_path / "ok_path.mcap"
    mcap_ok_path.write_bytes(mcap_ok)
    parsed_ok = mcap_parser.parse_container_bytes(mcap_ok, allow_non_kinematic_topics=True, capture_mcap_timing=True)
    assert parsed_ok.undecoded_message_count == 0
    assert parsed_ok.skipped_non_kinematic_count == 2
    assert "/plan (nav_msgs/msg/Path) x2" in " ".join(parsed_ok.warnings)  # N1
    assert parsed_ok.mcap_channels is not None and len(parsed_ok.mcap_channels) == 1  # NEW-2
    rc, _, _ = mcp_server._invoke_cli(["runtime-audit", str(mcap_ok_path), "--ignore-non-kinematic", "--fail-on-issues", "--json"])
    assert rc == 0


def test_b1_aux_cdr_valid_only_opt_in_and_corrupt_always_blocked() -> None:
    valid_samples = [
        ("geometry_msgs/msg/PoseStamped", _cdr_pose_stamped()),
        ("geometry_msgs/msg/PoseWithCovarianceStamped", _cdr_pose_cov_stamped()),
        ("nav_msgs/msg/Path", _cdr_path(0)),
    ]
    for schema, payload in valid_samples:
        st_off: dict = {"undecoded": 0, "skipped_non_kinematic": 0}
        mcap_parser._ingest_ros2_message(
            topic="/aux", schema_name=schema, msg_encoding="cdr", msg_bytes=payload,
            log_time_ns=1_000_000_000, channel_id=1, frames=[], ros2_indices=set(),
            state=st_off, allow_non_kinematic_topics=False, undecoded_counts={}, evaluated_topics_set=set(),
        )
        assert st_off["undecoded"] == 1 and st_off["skipped_non_kinematic"] == 0

        st_on: dict = {"undecoded": 0, "skipped_non_kinematic": 0}
        mcap_parser._ingest_ros2_message(
            topic="/aux", schema_name=schema, msg_encoding="cdr", msg_bytes=payload,
            log_time_ns=1_000_000_000, channel_id=1, frames=[], ros2_indices=set(),
            state=st_on, allow_non_kinematic_topics=True, undecoded_counts={}, evaluated_topics_set=set(),
        )
        assert st_on["undecoded"] == 0 and st_on["skipped_non_kinematic"] == 1

        # Truncated / corrupt payload MUST NEVER be skipped even with opt-in!
        st_bad: dict = {"undecoded": 0, "skipped_non_kinematic": 0}
        mcap_parser._ingest_ros2_message(
            topic="/aux", schema_name=schema, msg_encoding="cdr", msg_bytes=b"\x00\x01\x00\x00\x01",
            log_time_ns=1_000_000_000, channel_id=1, frames=[], ros2_indices=set(),
            state=st_bad, allow_non_kinematic_topics=True, undecoded_counts={}, evaluated_topics_set=set(),
        )
        assert st_bad["undecoded"] == 1 and st_bad["skipped_non_kinematic"] == 0

    # Wrong encoding must fail closed.
    st_enc: dict = {"undecoded": 0, "skipped_non_kinematic": 0}
    mcap_parser._ingest_ros2_message(
        topic="/aux", schema_name="nav_msgs/msg/Path", msg_encoding="json", msg_bytes=_cdr_path(0),
        log_time_ns=1_000_000_000, channel_id=1, frames=[], ros2_indices=set(),
        state=st_enc, allow_non_kinematic_topics=True, undecoded_counts={}, evaluated_topics_set=set(),
    )
    assert st_enc["undecoded"] == 1


def test_b2_m4_m5_chunk_timing_root_symlink_invalid_meta_and_overwrite(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    shard_dir = ds / "data" / "chunk-000"
    meta_dir = ds / "meta"
    shard_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    info = meta_dir / "info.json"
    info.write_text(json.dumps({"fps": 10.0}), encoding="utf-8")
    shard = shard_dir / "file-000.parquet"
    shard.write_bytes(b"")

    hz, src, sha, resolved_info = cli._resolve_chunk_timing(shard, None, allowed_root=ds)
    assert hz == pytest.approx(10.0)
    assert src == "lerobot_meta_fps"
    assert len(sha) == 64 and resolved_info == info.resolve()

    # B2: MCP --root confined to data/chunk-000 MUST NOT read ds/meta/info.json!
    hz_esc, src_esc, _, info_esc = cli._resolve_chunk_timing(shard, None, allowed_root=shard_dir)
    assert hz_esc == pytest.approx(30.0) and src_esc == "default" and info_esc is None

    # M4: Unrelated non-parquet file ignores sibling meta/info.json.
    csv_file = ds / "log.csv"
    csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
    hz_csv, src_csv, _, _ = cli._resolve_chunk_timing(csv_file, None)
    assert hz_csv == pytest.approx(30.0) and src_csv == "default"

    # M4: Duplicate JSON keys, non-object root, bool/NaN/overflow fps all fail closed.
    for bad_text in (
        '{"fps": 100, "fps": 5}',
        "[]",
        '{"fps": true}',
        '{"fps": "10"}',
        '{"fps": ' + ("9" * 400) + "}",
    ):
        info.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError):
            cli._resolve_chunk_timing(shard, None)

    # B2: Parent symlink to outside directory must be refused.
    ext_meta = tmp_path / "ext_meta"
    ext_meta.mkdir()
    (ext_meta / "info.json").write_text('{"fps": 5}', encoding="utf-8")
    sym_ds = tmp_path / "sym_ds"
    sym_ds.mkdir()
    (sym_ds / "meta").symlink_to(ext_meta)
    sym_shard_dir = sym_ds / "data" / "chunk-000"
    sym_shard_dir.mkdir(parents=True)
    sym_shard = sym_shard_dir / "file-000.parquet"
    sym_shard.write_bytes(b"")
    with pytest.raises(ValueError, match="symlink"):
        cli._resolve_chunk_timing(sym_shard, None)


def test_b3_b4_m1_zero_log_time_headerless_and_per_channel_regression() -> None:
    frames: list[dict] = []
    ros2_idx: set[int] = set()
    state: dict = {"undecoded": 0, "skipped_non_kinematic": 0}
    # B4: Valid log_time_ns == 0 MUST NOT fall back to header stamp 42.0!
    mcap_parser._ingest_ros2_message(
        topic="/odom_vel", schema_name="geometry_msgs/msg/TwistStamped", msg_encoding="cdr",
        msg_bytes=_cdr_twist_stamped(42, 0), log_time_ns=0, channel_id=1,
        frames=frames, ros2_indices=ros2_idx, state=state, allow_non_kinematic_topics=False,
        undecoded_counts={}, evaluated_topics_set=set(),
    )
    mcap_parser._ingest_ros2_message(
        topic="/odom_vel", schema_name="geometry_msgs/msg/TwistStamped", msg_encoding="cdr",
        msg_bytes=_cdr_twist_stamped(42, 100_000_000), log_time_ns=100_000_000, channel_id=1,
        frames=frames, ros2_indices=ros2_idx, state=state, allow_non_kinematic_topics=False,
        undecoded_counts={}, evaluated_topics_set=set(),
    )
    # B3: Per-channel backward recording timestamp (100ms -> 50ms) MUST increment counter!
    mcap_parser._ingest_ros2_message(
        topic="/odom_vel", schema_name="geometry_msgs/msg/TwistStamped", msg_encoding="cdr",
        msg_bytes=_cdr_twist_stamped(42, 50_000_000), log_time_ns=50_000_000, channel_id=1,
        frames=frames, ros2_indices=ros2_idx, state=state, allow_non_kinematic_topics=False,
        undecoded_counts={}, evaluated_topics_set=set(),
    )
    # M1: Header-less Twist MUST NOT synthesize fake header_stamp!
    mcap_parser._ingest_ros2_message(
        topic="/cmd_vel", schema_name="geometry_msgs/msg/Twist", msg_encoding="cdr",
        msg_bytes=_cdr_twist(), log_time_ns=120_000_000, channel_id=2,
        frames=frames, ros2_indices=ros2_idx, state=state, allow_non_kinematic_topics=False,
        undecoded_counts={}, evaluated_topics_set=set(),
    )
    assert frames[0]["timestamp_ns"] == 0 and frames[0]["header_stamp"] == pytest.approx(42.0)
    assert frames[1]["timestamp_ns"] == 100_000_000
    assert state["channel_clock_regressions"] == 1
    assert "header_stamp" not in frames[3]
    merged = mcap_parser._merge_simultaneous_ros2_frames(frames, ros2_idx)
    assert merged[0]["timestamp_ns"] == 0
    assert merged[0]["header_stamp"] == pytest.approx(42.0)


def test_b6_m9_m10_sim_check_yaml_gains_brackets_and_linear_numbers() -> None:
    yaml_text = """
simulation_dt: 0.002
control_decimation: 10
kps: [100, 100, 50, 50]
kds: [2, 2, 1, 1]
default_angles: [-0.1, 0.0, # comment
                 0.2, 0.0]
num_actions: 4
num_obs: 47
"""
    info = sim_check.parse_sim_artifact(yaml_text, file_name="g1.yaml")
    assert info["physics_dt"] == pytest.approx(0.002)
    assert info["control_hz"] == pytest.approx(50.0)
    assert info["kp"] == [100.0, 100.0, 50.0, 50.0]
    assert info["kd"] == [2.0, 2.0, 1.0, 1.0]
    assert not info["issues"]

    # B6: Incomplete gains without joint_names MUST fail SR03 against num_actions!
    bad_len = sim_check.parse_sim_artifact(
        "num_actions: 4\nkps: [12, 12, 12, 12]\nkds: [2, 2]\ndefault_angles: [0, 0, 0, 0]\n",
        file_name="bad_kd.yaml",
    )
    assert any(code == "SR03" and field == "kd" for code, field, _ in bad_len["issues"])

    # B6: Conflicting alias declarations kp + kps MUST fail SR03 (never concatenated).
    bad_alias = sim_check.parse_sim_artifact(
        "num_actions: 2\nkp: [10, 10]\nkps: [20, 20]\n",
        file_name="bad_alias.yaml",
    )
    assert any(code == "SR03" and field == "kp" for code, field, _ in bad_alias["issues"])

    # M9: Mismatched bracket types MUST be rejected.
    with pytest.raises(ValueError, match="mismatched|Unmatched"):
        sim_check._parse_simple_yaml("bad: [1, 2}\n")

    # M10: Huge malformed numeric token completes quickly (linear-time, no ReDoS).
    long_tok = "1" * 4000 + "x"
    assert sim_check._parse_yaml_scalar(long_tok) == long_tok


def test_p11_chunk_audit_10hz_and_shifted_gap() -> None:
    healthy = [{"episode_index": 0, "frame_index": i, "timestamp": i * 0.1, "action": [0.1, 0.2]} for i in range(20)]
    res_ok = audit_action_chunks(healthy, file_name="ok.parquet", control_hz=10.0, control_hz_source="lerobot_meta_fps")
    assert res_ok["timing_status"] == "PASS" and res_ok["stall_count"] == 0

    # N4: Shift ALL subsequent timestamps by +0.25s so it's a pure 350ms gap with ZERO reversal.
    shifted = [
        {**f, "timestamp": f["timestamp"] + (0.25 if i >= 10 else 0.0)}
        for i, f in enumerate(healthy)
    ]
    res_gap = audit_action_chunks(shifted, file_name="gap.parquet", control_hz=10.0, control_hz_source="lerobot_meta_fps")
    assert res_gap["timing_status"] == "FAIL" and res_gap["frame_gap_count"] == 1
    assert res_gap["integrity_issue_count"] == 0


def test_m7_m8_mcp_compact_real_curate_schema_and_priority() -> None:
    # Real curate_frames output (M7/N5)!
    frames = [{"episode_index": 0, "frame_index": i, "timestamp": i * 0.1, "action": [0.1 * i, 0.2], "observation.state": [0.0, 0.1]} for i in range(25)]
    real_rep = curate_frames(frames, file_name="real.jsonl")
    compact = mcp_server._compact_curation_report(real_rep)
    assert len(json.dumps(compact, indent=2)) <= 8192
    assert compact["curation_sha256"] == real_rep["curation_sha256"]
    assert compact["omitted_episode_count"] == max(0, len(real_rep["episodes"]) - len(compact.get("top_episodes", [])))

    # Late ERROR finding after 12 WARN findings MUST be prioritized to top_findings!
    findings = [{"code": f"W{i}", "severity": "WARN", "title": "w", "detail": "d"} for i in range(12)]
    findings.append({"code": "E_LATE", "severity": "ERROR", "title": "fatal", "detail": "boom", "metrics": {"subtype": "DIM_MISMATCH"}})
    fake_dc = dict(real_rep)
    fake_dc["dataset_checks"] = {"verdict": "FAIL", "error_count": 1, "warn_count": 12, "video_check_status": "SKIPPED", "declared_fps": 10.0, "checks_sha256": "c" * 64, "findings": findings}
    c2 = mcp_server._compact_curation_report(fake_dc)
    assert c2["dataset_checks"]["warn_count"] == 12
    assert c2["dataset_checks"]["video_check_status"] == "SKIPPED"
    assert c2["dataset_checks"]["checks_sha256"] == "c" * 64
    assert c2["dataset_checks"]["top_findings"][0]["code"] == "E_LATE"
    assert c2["dataset_checks"]["top_findings"][0]["subtype"] == "DIM_MISMATCH"


def test_p13_db3_and_ros1_container_error_hints() -> None:
    db3_exc = mcap_parser.UnsupportedMessageEncodingError(
        "ROS 2 SQLite (.db3) contains 10 undecodable binary message(s).",
        file_format="ROS 2 SQLite (.db3)",
    )
    rendered_db3 = cli._format_cli_error(db3_exc)
    assert "ROS 2 .db3" in rendered_db3 and "ros2 bag info" in rendered_db3 and "mcap filter" not in rendered_db3

    bag_exc = mcap_parser.UnsupportedMessageEncodingError(
        "ROS 1 Bag (.bag) contains 3 undecodable binary message(s).",
        file_format="ROS 1 Bag (.bag)",
    )
    rendered_bag = cli._format_cli_error(bag_exc)
    assert "rosbag info" in rendered_bag and "mcap filter" not in rendered_bag


def test_b3_channel_clock_regression_fails_chunk_audit_all_containers(tmp_path: Path) -> None:
    # Recording order 0, 100, 50, 150 ms on the same JointState channel MUST fail chunk-audit across MCAP, DB3, ROS1!
    ts_ms = [0, 100, 50, 150, 200, 250]
    mcap_msgs = [
        (1, i, t * 1_000_000, t * 1_000_000, _cdr_joint_state(0, t * 1_000_000, [0.1 * i, 0.2]))
        for i, t in enumerate(ts_ms)
    ]
    mcap_path = tmp_path / "reg.mcap"
    mcap_path.write_bytes(_build_mcap([(1, "sensor_msgs/msg/JointState", "ros2msg")], [(1, 1, "/joint_states", "cdr")], mcap_msgs))
    rc, out, _ = mcp_server._invoke_cli(["chunk-audit", str(mcap_path), "--control-hz", "20", "--fail-on-issues", "--json"])
    rep = json.loads(out)
    assert rc == 1 and rep["severity"] == "FAIL" and rep["integrity_counts"].get("channel_clock_regression", 0) >= 1

    db3_msgs = [(1, t * 1_000_000, _cdr_joint_state(0, t * 1_000_000, [0.1 * i, 0.2])) for i, t in enumerate(ts_ms)]
    db3_path = tmp_path / "reg.db3"
    db3_path.write_bytes(_build_db3(tmp_path, [(1, "/joint_states", "sensor_msgs/msg/JointState", "cdr")], db3_msgs))
    rc_db3, out_db3, _ = mcp_server._invoke_cli(["chunk-audit", str(db3_path), "--control-hz", "20", "--fail-on-issues", "--json"])
    rep_db3 = json.loads(out_db3)
    assert rc_db3 == 1 and rep_db3["severity"] == "FAIL" and rep_db3["integrity_counts"].get("channel_clock_regression", 0) >= 1

    bag_msgs = [(1, 0, t * 1_000_000, _ros1_joint_state(0, t * 1_000_000, [0.1 * i, 0.2])) for i, t in enumerate(ts_ms)]
    bag_path = tmp_path / "reg.bag"
    bag_path.write_bytes(_build_ros1_bag([(1, "/joint_states", "sensor_msgs/JointState")], bag_msgs))
    rc_bag, out_bag, _ = mcp_server._invoke_cli(["chunk-audit", str(bag_path), "--control-hz", "20", "--fail-on-issues", "--json"])
    rep_bag = json.loads(out_bag)
    assert rc_bag == 1 and rep_bag["severity"] == "FAIL" and rep_bag["integrity_counts"].get("channel_clock_regression", 0) >= 1


def test_b4_m1_zero_log_time_runtime_parity_db3_null_and_zero_frozen_header(tmp_path: Path) -> None:
    # B4: MCAP starting at log_time_ns == 0 MUST match between clean_frames and runtime_frames!
    mcap_zero = _build_mcap(
        [(1, "geometry_msgs/msg/TwistStamped", "ros2msg")],
        [(1, 1, "/odom_vel", "cdr")],
        [
            (1, 0, 0, 0, _cdr_twist_stamped(42, 0, 0.5)),
            (1, 1, 50_000_000, 50_000_000, _cdr_twist_stamped(42, 50_000_000, 0.5)),
        ],
    )
    parsed = mcap_parser.parse_container_bytes(mcap_zero, capture_mcap_timing=True)
    assert [f["timestamp"] for f in parsed.clean_frames] == [0.0, 0.05]
    assert [f["timestamp"] for f in parsed.runtime_frames] == [0.0, 0.05]

    # B4: DB3 NULL timestamp MUST NOT be coerced to 0!
    import sqlite3

    db3_null = tmp_path / "null_ts.db3"
    conn = sqlite3.connect(str(db3_null))
    conn.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT)")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
    conn.execute("INSERT INTO topics VALUES (1, '/cmd_vel', 'geometry_msgs/msg/Twist', 'cdr')")
    conn.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (1, NULL, ?)", (_cdr_twist(0.4),))
    conn.commit()
    conn.close()
    parsed_null = mcap_parser.parse_container_bytes(db3_null.read_bytes())
    assert "timestamp_ns" not in parsed_null.clean_frames[0]
    assert "timestamp" not in parsed_null.clean_frames[0]

    # M1: Zero-frozen header_stamp over 8 advancing log timestamps MUST trigger SENSOR_DRIVER_STALL!
    stall_msgs = [
        (1, i, (i + 1) * 100_000_000, (i + 1) * 100_000_000, _cdr_twist_stamped(0, 0, 0.5))
        for i in range(8)
    ]
    stall_path = tmp_path / "zero_stall.mcap"
    stall_path.write_bytes(_build_mcap([(1, "geometry_msgs/msg/TwistStamped", "ros2msg")], [(1, 1, "/odom_vel", "cdr")], stall_msgs))
    rc, out, _ = mcp_server._invoke_cli(["runtime-audit", str(stall_path), "--fail-on-issues", "--json"])
    assert rc == 1
    assert any(f.get("subtype") == "SENSOR_DRIVER_STALL" for f in json.loads(out).get("findings", []))

    # M1: ROS 1 JointState preserves header_stamp.
    bag_js = _build_ros1_bag(
        [(1, "/joint_states", "sensor_msgs/JointState")],
        [(1, 1, 0, _ros1_joint_state(7, 500_000_000, [0.1, 0.2]))],
    )
    p_bag = mcap_parser.parse_container_bytes(bag_js)
    assert p_bag.clean_frames[0]["header_stamp"] == pytest.approx(7.5)


def test_b5_new3_m2_100hz_jointstate_no_frankenstein_header_and_nan_zoh(tmp_path: Path) -> None:
    # B5: 95 samples of 100 Hz JointState MUST NOT lose 75 samples to 50 ms bucketing!
    msgs = [
        (1, i, i * 10_000_000, i * 10_000_000, _cdr_joint_state(i // 100, (i % 100) * 10_000_000, [0.01 * i, 0.2]))
        for i in range(95)
    ]
    p_100 = tmp_path / "js_100hz.mcap"
    p_100.write_bytes(_build_mcap([(1, "sensor_msgs/msg/JointState", "ros2msg")], [(1, 1, "/joint_states", "cdr")], msgs))
    parsed = mcap_parser.parse_container_bytes(p_100.read_bytes())
    assert len(parsed.clean_frames) == 95
    rc, out, _ = mcp_server._invoke_cli(["chunk-audit", str(p_100), "--control-hz", "100", "--fail-on-issues", "--json"])
    rep = json.loads(out)
    assert rc == 0 and rep["frame_gap_count"] == 0 and rep["severity"] == "PASS"

    # NEW-3: Sample A (20ms, hdr 12.0, [1]) + Sample B (10ms, hdr 10.0, [2]) MUST NOT mix header/action!
    raw = [
        {"timestamp_ns": 20_000_000, "timestamp": 0.02, "header_stamp": 12.0, "action": [1.0]},
        {"timestamp_ns": 10_000_000, "timestamp": 0.01, "header_stamp": 10.0, "action": [2.0]},
    ]
    merged = mcap_parser._merge_simultaneous_ros2_frames(raw, {0, 1})
    assert len(merged) == 2
    by_ts = {m["timestamp_ns"]: m for m in merged}
    assert by_ts[10_000_000]["header_stamp"] == pytest.approx(10.0) and by_ts[10_000_000]["action"] == [2.0]
    assert by_ts[20_000_000]["header_stamp"] == pytest.approx(12.0) and by_ts[20_000_000]["action"] == [1.0]

    # M2: Explicit NaN clearance MUST NOT be replaced by previous finite 1.23, and 1.000s MUST NOT ZOH to 1.124s!
    zoh_frames = [
        {"timestamp_ns": 1_000_000_000, "timestamp": 1.0, "sensor_state": {"min_clearance_m": 1.23}, "navigation": {"nearest_human_dist_m": 1.23}},
        {"timestamp_ns": 1_050_000_000, "timestamp": 1.05, "sensor_state": {"min_clearance_m": float("nan")}, "navigation": {"nearest_human_dist_m": float("nan")}},
        {"timestamp_ns": 1_124_000_000, "timestamp": 1.124, "navigation": {"ego_speed_mps": 0.5}},
    ]
    m_zoh = mcap_parser._merge_simultaneous_ros2_frames(zoh_frames, {0, 1, 2})
    assert math.isnan(m_zoh[1]["sensor_state"]["min_clearance_m"])
    assert "min_clearance_m" not in m_zoh[2].get("sensor_state", {})

    # M2: Even without NaN, 1.000s clearance MUST NOT apply to 1.124s speed (> 100 ms!).
    zoh_gap = [
        {"timestamp_ns": 1_000_000_000, "timestamp": 1.0, "sensor_state": {"min_clearance_m": 1.23}, "navigation": {"nearest_human_dist_m": 1.23}},
        {"timestamp_ns": 1_124_000_000, "timestamp": 1.124, "navigation": {"ego_speed_mps": 0.5}},
    ]
    m_gap = mcap_parser._merge_simultaneous_ros2_frames(zoh_gap, {0, 1})
    assert "min_clearance_m" not in m_gap[1].get("sensor_state", {})


def test_b6_new5_m9_sim_check_dict_gains_joints_conflict_quotes_and_strings() -> None:
    # B6: Dict-format gains ignoring num_actions MUST fail SR03!
    bad_dict = sim_check.parse_sim_artifact("num_actions: 4\nkps: [12, 12, 12, 12]\nkds: {a: 2, b: 2}\n", file_name="dict.yaml")
    assert any(code == "SR03" and field == "kd" for code, field, _ in bad_dict["issues"])
    assert not sim_check.check_sim_to_real_configs(bad_dict)["passed"]

    # B6: joint_names length conflicting with num_actions MUST fail SR05!
    bad_jlen = sim_check.parse_sim_artifact("num_actions: 4\njoint_names: [a, b]\nkps: [12, 12]\nkds: [2, 2]\n", file_name="jlen.yaml")
    assert any(code == "SR05" for code, _, _ in bad_jlen["issues"])
    assert not sim_check.check_sim_to_real_configs(bad_jlen)["passed"]

    # NEW-5: '--1', '-+2', '²' stay strings and never crash int().
    parsed_names = sim_check._parse_simple_yaml("joint_names: [--1, -+2, ²]\n")
    assert parsed_names["joint_names"] == ["--1", "-+2", "²"]

    # M9: Quoted mapping key containing ':' stays intact.
    parsed_colon = sim_check._parse_simple_yaml('x: {"a:b": 2}\n')
    assert parsed_colon == {"x": {"a:b": 2}}

    # M9: Escaped quote before '#' and multiline quoted string containing '#'.
    parsed_esc = sim_check._parse_simple_yaml('x: ["foo\\"bar", # comment\n "b#c"]\n')
    assert parsed_esc == {"x": ['foo"bar', "b#c"]}


def test_m3_m4_m5_m6_chunk_audit_uniform_inf_limit_digest_and_csv_dir_protection(tmp_path: Path) -> None:
    # M3: 5 Hz + 80 ms inference MUST consistently FAIL (default max_inference_ms = 50.0) across ALL sources!
    frames = [
        {"episode_index": 0, "frame_index": i, "timestamp": i * 0.2, "action": [0.1 * i, 0.2], "inference_ms": 80.0 if i == 5 else 10.0}
        for i in range(20)
    ]
    r_def = audit_action_chunks(frames, file_name="f.parquet", control_hz=5.0, control_hz_source="default")
    r_cli = audit_action_chunks(frames, file_name="f.parquet", control_hz=5.0, control_hz_source="cli")
    r_meta = audit_action_chunks(frames, file_name="f.parquet", control_hz=5.0, control_hz_source="lerobot_meta_fps", metadata_sha256="a" * 64)
    assert r_def["max_inference_ms"] == r_cli["max_inference_ms"] == r_meta["max_inference_ms"] == 50.0
    assert r_def["passed"] is False and r_cli["passed"] is False and r_meta["passed"] is False

    # M3: Invalid control_hz_source MUST raise ValueError.
    with pytest.raises(ValueError, match="control_hz_source"):
        audit_action_chunks(frames, file_name="f.parquet", control_hz=5.0, control_hz_source="bogus")

    # M6: Distinct sources and metadata digests MUST produce distinct chunk_audit_sha256!
    r_meta2 = audit_action_chunks(frames, file_name="f.parquet", control_hz=5.0, control_hz_source="lerobot_meta_fps", metadata_sha256="b" * 64)
    assert len({r_def["chunk_audit_sha256"], r_cli["chunk_audit_sha256"], r_meta["chunk_audit_sha256"], r_meta2["chunk_audit_sha256"]}) == 4

    # M4: Directory containing ONLY CSV (no .parquet) MUST ignore meta/info.json!
    csv_dir = tmp_path / "csv_only"
    (csv_dir / "meta").mkdir(parents=True)
    (csv_dir / "meta" / "info.json").write_text('{"fps": 5}', encoding="utf-8")
    (csv_dir / "log.csv").write_text("episode_index,frame_index,timestamp,action_0\n0,0,0.0,0.1\n", encoding="utf-8")
    hz_c, src_c, _, _ = cli._resolve_chunk_timing(csv_dir, None)
    assert hz_c == 30.0 and src_c == "default"

    # M5: Empty {} meta/info.json MUST still be protected against --out overwrite!
    pq_dir = tmp_path / "pq_empty_meta"
    (pq_dir / "meta").mkdir(parents=True)
    info = pq_dir / "meta" / "info.json"
    info.write_text("{}", encoding="utf-8")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    pq.write_table(
        pa.Table.from_pylist([{"episode_index": 0, "frame_index": i, "timestamp": i * 0.1, "action": [0.1, 0.2]} for i in range(5)]),
        pq_dir / "ep.parquet",
    )
    with pytest.raises(ValueError, match="replace an input file|Refusing to overwrite"):
        mcp_server._invoke_cli(["chunk-audit", str(pq_dir), "--out", str(info)])
    assert info.read_text(encoding="utf-8") == "{}"


def test_new4_m8_mcp_worst_joint_first_and_hard_8192_budget() -> None:
    # NEW-4: Joint 63 with 0.5 offset MUST appear in top_joints[0]!
    drift_joints = [{"joint_index": i, "mean_offset": 0.0, "std_offset": 0.0, "verdict": "ok"} for i in range(64)]
    drift_joints[63] = {"joint_index": 63, "mean_offset": 0.5, "std_offset": 0.01, "verdict": "significant_offset"}
    rep = {
        "present": True,
        "curation_sha256": "a" * 64,
        "input_raw_sha256": "b" * 64,
        "overall_status": "REVIEW",
        "coverage": {"status": "complete", "total_rows": 440, "loaded_rows": 440, "reasons": []},
        "calibration_drift": {"present": True, "verdict": "significant_offset", "worst_joint": 63, "max_abs_offset": 0.5, "joints": drift_joints},
        "quarantine_episode_indices": [1_000_000_000_000 + i for i in range(22)],
        "review_episode_indices": [],
        "short_episode_indices": [],
        "keep_episode_indices": [],
        "episodes": [
            {
                "episode_index": 1_000_000_000_000 + i,
                "frame_count": 20,
                "p95_jerk": 12.34,
                "motionless_frac": 0.5,
                "action_hold_fraction": 0.5,
                "review_reasons": [f"reason_very_long_detail_{i}_{j}" for j in range(6)],
                "status": "QUARANTINE",
            }
            for i in range(22)
        ],
        "zero_variance_action_dims": list(range(64)),
        "zero_variance_state_dims": list(range(64)),
        "invalid_samples": [{"episode_index": 1_000_000_000_000 + i, "frame_index": i, "reason": "nan_value_in_action"} for i in range(16)],
        "dataset_checks": {
            "verdict": "FAIL",
            "error_count": 10,
            "warn_count": 10,
            "video_check_status": "SKIPPED",
            "checks_sha256": "c" * 64,
            "findings": [
                {"code": f"ERR_{i}", "severity": "ERROR", "title": "Dimension mismatch " + "x" * 40, "detail": "d" * 160}
                for i in range(15)
            ],
        },
    }
    compact = mcp_server._compact_curation_report(rep)
    assert compact["calibration_drift"]["top_joints"][0]["joint_index"] == 63
    rendered = json.dumps(compact, indent=2)
    assert len(rendered) <= 8192
    assert compact["curation_sha256"] == "a" * 64
    assert compact["details_omitted"] is True


def test_n3_n6_custom_lz4scan_schema_from_real_db3_and_mcap(tmp_path: Path) -> None:
    # N3 & N6: Schema containing substring 'LZ4' MUST route to container-specific hint, NOT pip install [lz4]!
    db3_bytes = _build_db3(
        tmp_path,
        [(1, "/lidar", "custom/LZ4Scan", "cdr")],
        [(1, 1_000_000_000, b"\x00\x01\x00\x00\x01\x02\x03\x04")],
    )
    with pytest.raises(mcap_parser.UnsupportedMessageEncodingError) as exc_db3:
        mcap_parser.parse_container_bytes(db3_bytes)
    hint_db3 = cli._format_cli_error(exc_db3.value)
    assert "ros2 bag info" in hint_db3 and "worldflux-cli[lz4]" not in hint_db3 and "mcap filter" not in hint_db3

    mcap_bytes = _build_mcap(
        [(1, "custom/LZ4Scan", "ros2msg")],
        [(1, 1, "/lidar", "cdr")],
        [(1, 0, 1_000_000_000, 1_000_000_000, b"\x00\x01\x00\x00\x01\x02\x03\x04")],
    )
    with pytest.raises(mcap_parser.UnsupportedMessageEncodingError) as exc_mcap:
        mcap_parser.parse_container_bytes(mcap_bytes)
    hint_mcap = cli._format_cli_error(exc_mcap.value)
    assert "mcap filter" in hint_mcap and "worldflux-cli[lz4]" not in hint_mcap


def test_r3_new1_aux_cdr_nul_termination_trailing_bytes_and_nan_pose(tmp_path: Path) -> None:
    valid = _cdr_path(1, "odom", "base_link")
    assert mcap_parser._validate_aux_ros2_cdr("nav_msgs/msg/Path", valid) is True

    # Missing NUL terminator inside Path PoseStamped frame_id MUST fail closed!
    bad_nul = valid.replace(b"base_link\x00", b"base_linkX")
    assert mcap_parser._validate_aux_ros2_cdr("nav_msgs/msg/Path", bad_nul) is False

    # Trailing non-zero garbage bytes MUST fail closed!
    assert mcap_parser._validate_aux_ros2_cdr("nav_msgs/msg/Path", valid + b"\x01\x02\x03\x04") is False

    # NaN float64 inside PoseStamped MUST fail closed!
    nan_pose = _cdr_pose_stamped(frame_id="odom")[:-8] + struct.pack("<d", float("nan"))
    assert mcap_parser._validate_aux_ros2_cdr("geometry_msgs/msg/PoseStamped", nan_pose) is False

    # End-to-end MCAP & DB3 reject bad_nul Path even with --ignore-non-kinematic!
    js = _cdr_joint_state(1, 0, [0.1, 0.2])
    mcap_bad = _build_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg"), (2, "nav_msgs/msg/Path", "ros2msg")],
        [(1, 1, "/joint_states", "cdr"), (2, 2, "/plan", "cdr")],
        [(1, 0, 1_000_000_000, 1_000_000_000, js), (2, 0, 1_000_000_000, 1_000_000_000, bad_nul)],
    )
    assert mcap_parser.parse_container_bytes(mcap_bad, allow_non_kinematic_topics=True).undecoded_message_count == 1
    db3_bad = _build_db3(
        tmp_path,
        [(1, "/joint_states", "sensor_msgs/msg/JointState", "cdr"), (2, "/plan", "nav_msgs/msg/Path", "cdr")],
        [(1, 1_000_000_000, js), (2, 1_000_000_000, bad_nul)],
    )
    assert mcap_parser.parse_container_bytes(db3_bad, allow_non_kinematic_topics=True).undecoded_message_count == 1


def _cdr_odom(sec: int, nsec: int, vx: float = 0.5) -> bytes:
    body = _cdr_header(sec, nsec, "odom")
    body = _pad(body, 4) + _ros_str("base_link")
    body = _pad(body, 8) + struct.pack("<7d", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    body += struct.pack("<36d", *([0.0] * 36))
    body += struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.0)
    return b"\x00\x01\x00\x00" + body


def test_r3_new2_mixed_100hz_jointstate_with_leading_odom_and_scan(tmp_path: Path) -> None:
    msgs: list[tuple[int, int, int, int, bytes]] = []
    # 100 Hz JointState starting at 20 ms with header_stamp = 10.0s + i*0.01s
    for i in range(95):
        t_ns = 20_000_000 + i * 10_000_000
        msgs.append((1, i, t_ns, t_ns, _cdr_joint_state(10, i * 10_000_000, [0.01 * i, 0.2])))
    # 20 Hz Odometry starting 8 ms EARLIER (12 ms) with header_stamp = 20.0s + i*0.05s
    for i in range(19):
        t_ns = 12_000_000 + i * 50_000_000
        msgs.append((2, i, t_ns, t_ns, _cdr_odom(20, i * 50_000_000, 0.5)))
    # LaserScan with NaN at 120 ms
    msgs.append((3, 0, 120_000_000, 120_000_000, _cdr_laserscan(30, 0, [float("nan")])))
    msgs.sort(key=lambda m: m[2])

    mcap_path = tmp_path / "mixed_100hz.mcap"
    mcap_path.write_bytes(
        _build_mcap(
            [
                (1, "sensor_msgs/msg/JointState", "ros2msg"),
                (2, "nav_msgs/msg/Odometry", "ros2msg"),
                (3, "sensor_msgs/msg/LaserScan", "ros2msg"),
            ],
            [(1, 1, "/joint_states", "cdr"), (2, 2, "/odom", "cdr"), (3, 3, "/scan", "cdr")],
            msgs,
        )
    )
    parsed = mcap_parser.parse_container_bytes(mcap_path.read_bytes())
    assert parsed.action_frames is not None and len(parsed.action_frames) == 95
    assert parsed.action_frames[0]["timestamp_ns"] == 20_000_000
    assert parsed.action_frames[0]["header_stamp"] == pytest.approx(10.0)

    # First action frame in clean_frames MUST also keep its own 20 ms / 10.0 header (no Frankenstein!).
    act_in_clean = [f for f in parsed.clean_frames if "action" in f]
    assert len(act_in_clean) == 95
    assert act_in_clean[0]["timestamp_ns"] == 20_000_000
    assert act_in_clean[0]["header_stamp"] == pytest.approx(10.0)
    assert all("sensor_state" not in f for f in act_in_clean)

    # End-to-end chunk-audit MUST PASS at 100 Hz with 0 gaps!
    rc, out, _ = mcp_server._invoke_cli(["chunk-audit", str(mcap_path), "--control-hz", "100", "--fail-on-issues", "--json"])
    rep = json.loads(out)
    assert rc == 0 and rep["severity"] == "PASS" and rep["frame_gap_count"] == 0 and rep["total_transitions"] == 94


def test_r3_new3_named_gain_dict_key_parity_and_order() -> None:
    # Different insertion order with undamped joint 'a' (kp=12, kd=0) MUST fail SR03 regardless of dict order!
    cfg_undamped = sim_check.parse_sim_artifact("num_actions: 2\nkps: {a: 12, b: 0}\nkds: {b: 2, a: 0}\n", file_name="ord.yaml")
    res_undamped = sim_check.check_sim_to_real_configs(cfg_undamped)
    assert res_undamped["passed"] is False
    assert any(f["code"] == "SR03" for f in res_undamped["findings"])

    # Mismatched key sets ({a, b} vs {c, d}) MUST fail SR03!
    cfg_disjoint = sim_check.parse_sim_artifact("num_actions: 2\nkps: {a: 12, b: 10}\nkds: {c: 2, d: 2}\n", file_name="dis.yaml")
    assert any(code == "SR03" for code, _, _ in cfg_disjoint["issues"])
    assert sim_check.check_sim_to_real_configs(cfg_disjoint)["passed"] is False


def test_r3_new4_mcap_json_channel_clock_regression(tmp_path: Path) -> None:
    log_ms = [0, 100, 50, 150, 200, 250]
    msgs = [
        (1, i, t * 1_000_000, t * 1_000_000, json.dumps({"timestamp": i * 0.05, "action": [0.1 * i, 0.2]}).encode("utf-8"))
        for i, t in enumerate(log_ms)
    ]
    p = tmp_path / "json_reg.mcap"
    p.write_bytes(_build_mcap([(1, "custom/JsonAct", "jsonschema")], [(1, 1, "/act", "json")], msgs))
    rc, out, _ = mcp_server._invoke_cli(["chunk-audit", str(p), "--control-hz", "20", "--fail-on-issues", "--json"])
    rep = json.loads(out)
    assert rc == 1 and rep["severity"] == "FAIL" and rep["integrity_counts"].get("channel_clock_regression", 0) == 1


def test_r3_new5_explicit_hz_still_protects_meta_info_json(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    ds = tmp_path / "ds_explicit_hz"
    shard_dir = ds / "data" / "chunk-000"
    meta_dir = ds / "meta"
    shard_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    info = meta_dir / "info.json"
    info.write_text("{}", encoding="utf-8")
    shard = shard_dir / "file-000.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"episode_index": 0, "frame_index": i, "timestamp": i * 0.1, "action": [0.1, 0.2]} for i in range(5)]),
        shard,
    )
    with pytest.raises(ValueError, match="replace an input file"):
        mcp_server._invoke_cli(["chunk-audit", str(shard), "--control-hz", "30", "--out", str(info)])
    assert info.read_text(encoding="utf-8") == "{}"


def test_r3_new6_zoh_keeps_winning_min_clearance_timestamp() -> None:
    # Causal ZOH: 0.2 m @ 1.000s is superseded by 2.0 m @ 1.020s, so speed @ 1.110s gets 2.0 m (90 ms), NEVER 0.2 m (110 ms expired!).
    frames = [
        {"timestamp_ns": 1_000_000_000, "timestamp": 1.000, "sensor_state": {"min_clearance_m": 0.2}},
        {"timestamp_ns": 1_020_000_000, "timestamp": 1.020, "sensor_state": {"min_clearance_m": 2.0}},
        {"timestamp_ns": 1_110_000_000, "timestamp": 1.110, "navigation": {"ego_speed_mps": 0.5}},
    ]
    merged = mcap_parser._merge_simultaneous_ros2_frames(frames, {0, 1, 2})
    speed_frame = [f for f in merged if "navigation" in f and "ego_speed_mps" in f["navigation"]][0]
    assert speed_frame["sensor_state"]["min_clearance_m"] == pytest.approx(2.0)


def test_r3_new7_fdopen_failure_does_not_leak_fd(tmp_path: Path, monkeypatch) -> None:
    import os

    f = tmp_path / "sample.bin"
    f.write_bytes(b"hello")
    closed: list[int] = []
    real_close = os.close

    def _boom_fdopen(fd: int, *args, **kwargs):
        raise RuntimeError("injected fdopen failure")

    def _track_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "fdopen", _boom_fdopen)
    monkeypatch.setattr(os, "close", _track_close)
    with pytest.raises(RuntimeError, match="injected fdopen failure"):
        mcap_parser.read_bounded_input_bytes(f, max_bytes=1024)
    assert len(closed) == 1

    closed.clear()
    with pytest.raises(RuntimeError, match="injected fdopen failure"):
        mcap_parser.read_bounded_file_nofollow(tmp_path, "sample.bin", max_bytes=1024, allowed_root=tmp_path)
    # Both dir_fd and opened file fd must be closed cleanly on fdopen failure.
    assert len(closed) == 2


def test_r3_new8_yaml_single_quote_empty_and_doubled_escape() -> None:
    assert sim_check._parse_simple_yaml("x: '' # tail\n") == {"x": ""}
    assert sim_check._parse_simple_yaml("x: 'a''''#b' # tail\n") == {"x": "a''#b"}
    assert sim_check._parse_simple_yaml("x: 'can''t #hide' # tail\n") == {"x": "can't #hide"}


def test_r3_new9_mcp_hard_8192_with_huge_coverage_reasons() -> None:
    rep = {
        "present": True,
        "curation_sha256": "a" * 64,
        "input_raw_sha256": "b" * 64,
        "overall_status": "REVIEW",
        "coverage": {"status": "partial", "total_rows": 100, "loaded_rows": 50, "reasons": ["X" * 9000]},
        "episodes": [],
    }
    compact = mcp_server._compact_curation_report(rep)
    rendered = json.dumps(compact, indent=2)
    assert len(rendered) <= 8192
    assert compact["curation_sha256"] == "a" * 64


def test_r4_new1_equal_value_remeasurement_preserves_latest_zoh_and_p10(tmp_path: Path) -> None:
    # Direction 1: LaserScan 1.0 m @ 1.000s + 1.0 m @ 1.020s + Odometry 2.0 m/s @ 1.110s MUST match 2-message baseline (P10 FAIL)!
    scan_1000 = _cdr_laserscan(1, 0, [1.0])
    scan_1020 = _cdr_laserscan(1, 20_000_000, [1.0])
    odom_1110 = _cdr_odom(1, 110_000_000, 2.0)
    schemas = [(1, "sensor_msgs/msg/LaserScan", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")]
    chans = [(1, 1, "/scan", "cdr"), (2, 2, "/odom", "cdr")]

    base_p = tmp_path / "clr_base.mcap"
    base_p.write_bytes(_build_mcap(schemas, chans, [(1, 0, 1_020_000_000, 1_020_000_000, scan_1020), (2, 0, 1_110_000_000, 1_110_000_000, odom_1110)]))
    tie_p = tmp_path / "clr_tie.mcap"
    tie_p.write_bytes(_build_mcap(schemas, chans, [(1, 0, 1_000_000_000, 1_000_000_000, scan_1000), (1, 1, 1_020_000_000, 1_020_000_000, scan_1020), (2, 0, 1_110_000_000, 1_110_000_000, odom_1110)]))

    _, base_out, _ = mcp_server._invoke_cli(["audit", str(base_p), "--format", "json"])
    _, tie_out, _ = mcp_server._invoke_cli(["audit", str(tie_p), "--format", "json"])
    b_rep, t_rep = json.loads(base_out), json.loads(tie_out)
    assert b_rep["passed"] is False and t_rep["passed"] is False
    assert b_rep["held_clearance_count"] == 1 and t_rep["held_clearance_count"] == 1
    assert "P10" in b_rep["failed_axioms"] and "P10" in t_rep["failed_axioms"]

    # Direction 2 (symmetric): Odometry 2.0 m/s @ 1.000s + 2.0 m/s @ 1.020s + LaserScan 1.0 m @ 1.110s MUST also FAIL P10!
    odom_1000 = _cdr_odom(1, 0, 2.0)
    odom_1020 = _cdr_odom(1, 20_000_000, 2.0)
    scan_1110 = _cdr_laserscan(1, 110_000_000, [1.0])
    sbase_p = tmp_path / "spd_base.mcap"
    sbase_p.write_bytes(_build_mcap(schemas, chans, [(2, 0, 1_020_000_000, 1_020_000_000, odom_1020), (1, 0, 1_110_000_000, 1_110_000_000, scan_1110)]))
    stie_p = tmp_path / "spd_tie.mcap"
    stie_p.write_bytes(_build_mcap(schemas, chans, [(2, 0, 1_000_000_000, 1_000_000_000, odom_1000), (2, 1, 1_020_000_000, 1_020_000_000, odom_1020), (1, 0, 1_110_000_000, 1_110_000_000, scan_1110)]))

    _, sb_out, _ = mcp_server._invoke_cli(["audit", str(sbase_p), "--format", "json"])
    _, st_out, _ = mcp_server._invoke_cli(["audit", str(stie_p), "--format", "json"])
    sb_rep, st_rep = json.loads(sb_out), json.loads(st_out)
    assert sb_rep["passed"] is False and st_rep["passed"] is False
    assert sb_rep["held_speed_count"] == 1 and st_rep["held_speed_count"] == 1
    assert "P10" in sb_rep["failed_axioms"] and "P10" in st_rep["failed_axioms"]


def test_r4_new2_json_payload_clock_regression_not_hidden_by_action_frames(tmp_path: Path) -> None:
    times = list(range(25))
    times[1], times[2] = 2, 1
    msgs = [
        (1, i, i * 50_000_000, i * 50_000_000, json.dumps({"timestamp": t * 0.05, "action": [t * 0.01, 0.2]}).encode("utf-8"))
        for i, t in enumerate(times)
    ]
    p = tmp_path / "json_payload_reg.mcap"
    p.write_bytes(_build_mcap([(1, "custom/JsonAct", "jsonschema")], [(1, 1, "/act", "json")], msgs))
    rc, out, _ = mcp_server._invoke_cli(["chunk-audit", str(p), "--control-hz", "20", "--fail-on-issues", "--json"])
    rep = json.loads(out)
    assert rc == 1 and rep["severity"] == "FAIL"
    assert rep["integrity_counts"].get("timestamp_not_increasing", 0) == 1


def test_r4_new3_empty_jointstate_stays_isolated_from_odom(tmp_path: Path) -> None:
    empty_js = _cdr_joint_state(10, 30_000_000, [])
    odom_42 = _cdr_odom(20, 0, 0.5)
    odom_50 = _cdr_odom(20, 8_000_000, 0.5)
    mcap_bytes = _build_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")],
        [(1, 1, "/joint_states", "cdr"), (2, 2, "/odom", "cdr")],
        [
            (2, 0, 42_000_000, 42_000_000, odom_42),
            (1, 0, 50_000_000, 50_000_000, empty_js),
            (2, 1, 50_000_000, 50_000_000, odom_50),
        ],
    )
    parsed = mcap_parser.parse_container_bytes(mcap_bytes)
    assert parsed.action_frames is not None and len(parsed.action_frames) == 1
    assert parsed.action_frames[0]["timestamp_ns"] == 50_000_000
    assert parsed.action_frames[0]["header_stamp"] == pytest.approx(10.03)
    # Must also remain isolated inside clean_frames (never merged into Odometry)!
    isolated_js = [
        f for f in parsed.clean_frames
        if f.get("timestamp_ns") == 50_000_000
        and f.get("header_stamp") == pytest.approx(10.03)
        and "navigation" not in f
    ]
    assert len(isolated_js) == 1
    assert not any("navigation" in f and f.get("header_stamp") == pytest.approx(10.03) for f in parsed.clean_frames)


def test_r5_new1_trailing_equal_remeasurement_preserves_p10_and_boundaries(tmp_path: Path) -> None:
    schemas = [(1, "sensor_msgs/msg/LaserScan", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")]
    chans = [(1, 1, "/scan", "cdr"), (2, 2, "/odom", "cdr")]

    def _run_clr_case(name: str, odom_ms_list: list[int]) -> dict:
        msgs = [(1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [1.0]))]
        for seq, ms in enumerate(odom_ms_list):
            ns = ms * 1_000_000
            msgs.append((2, seq, ns, ns, _cdr_odom(ms // 1000, (ms % 1000) * 1_000_000, 2.0)))
        p = tmp_path / f"{name}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, msgs))
        _, out, _ = mcp_server._invoke_cli(["audit", str(p), "--format", "json"])
        return json.loads(out)

    # All cases where earliest odom <= 100 ms after scan MUST stay P10 FAIL (even with trailing 101/110 ms equal sample or reversed order!).
    for name, odom_ms in (
        ("c_1090_1101", [1090, 1101]),
        ("c_1090_1110", [1090, 1110]),
        ("c_1110_1090", [1110, 1090]),
        ("c_1100_1110", [1100, 1110]),
    ):
        rep = _run_clr_case(name, odom_ms)
        assert rep["held_clearance_count"] == 1 and rep["passed"] is False and "P10" in rep["failed_axioms"], name

    # Exact 101 ms boundary (no sample <= 100 ms) MUST NOT hold clearance.
    rep_101 = _run_clr_case("c_1101_1110", [1101, 1110])
    assert rep_101["held_clearance_count"] == 0

    # Symmetric: Odom 2.0 m/s @ 1.000s + Scan 1.0 m @ (1.090s, 1.110s) and reversed order MUST stay P10 FAIL!
    for name, scan_ms in (("s_1090_1110", [1090, 1110]), ("s_1110_1090", [1110, 1090])):
        msgs = [(2, 0, 1_000_000_000, 1_000_000_000, _cdr_odom(1, 0, 2.0))]
        for seq, ms in enumerate(scan_ms):
            ns = ms * 1_000_000
            msgs.append((1, seq, ns, ns, _cdr_laserscan(ms // 1000, (ms % 1000) * 1_000_000, [1.0])))
        p = tmp_path / f"{name}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, msgs))
        _, out, _ = mcp_server._invoke_cli(["audit", str(p), "--format", "json"])
        rep = json.loads(out)
        assert rep["held_speed_count"] == 1 and rep["passed"] is False and "P10" in rep["failed_axioms"], name


def test_r6_new1_r6_new2_causal_zoh_immune_to_later_samples(tmp_path: Path) -> None:
    schemas = [(1, "sensor_msgs/msg/LaserScan", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")]
    chans = [(1, 1, "/scan", "cdr"), (2, 2, "/odom", "cdr")]

    def _run(name: str, msgs: list[tuple[int, int, int, int, bytes]]) -> dict:
        p = tmp_path / f"{name}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, msgs))
        _, out, _ = mcp_server._invoke_cli(["audit", str(p), "--format", "json"])
        return json.loads(out)

    # R6-NEW-1 dir 1: stricter later speed (2.1 @ 1.110) MUST NOT hide P10 violation at 1.090!
    r1 = _run("r6_1a", [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [1.0])),
        (2, 0, 1_090_000_000, 1_090_000_000, _cdr_odom(1, 90_000_000, 2.0)),
        (2, 1, 1_110_000_000, 1_110_000_000, _cdr_odom(1, 110_000_000, 2.1)),
    ])
    assert r1["held_clearance_count"] == 1 and r1["passed"] is False and "P10" in r1["failed_axioms"]

    # R6-NEW-1 dir 2: stricter later clearance (0.9 @ 1.110) MUST NOT hide P10 violation at 1.090!
    r2 = _run("r6_1b", [
        (2, 0, 1_000_000_000, 1_000_000_000, _cdr_odom(1, 0, 2.0)),
        (1, 0, 1_090_000_000, 1_090_000_000, _cdr_laserscan(1, 90_000_000, [1.0])),
        (1, 1, 1_110_000_000, 1_110_000_000, _cdr_laserscan(1, 110_000_000, [0.9])),
    ])
    assert r2["held_speed_count"] == 1 and r2["passed"] is False and "P10" in r2["failed_axioms"]

    # R6-NEW-2 dir 1: later safe clearance (8.0 @ 1.110) MUST NOT hide P10 violation at 1.090!
    r3 = _run("r6_2a", [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [1.0])),
        (2, 0, 1_090_000_000, 1_090_000_000, _cdr_odom(1, 90_000_000, 2.0)),
        (1, 1, 1_110_000_000, 1_110_000_000, _cdr_laserscan(1, 110_000_000, [8.0])),
    ])
    assert r3["held_clearance_count"] == 1 and r3["passed"] is False and "P10" in r3["failed_axioms"]

    # R6-NEW-2 dir 2: later safe speed (0.0 @ 1.110) MUST NOT hide P10 violation at 1.090!
    r4 = _run("r6_2b", [
        (2, 0, 1_000_000_000, 1_000_000_000, _cdr_odom(1, 0, 2.0)),
        (1, 0, 1_090_000_000, 1_090_000_000, _cdr_laserscan(1, 90_000_000, [1.0])),
        (2, 1, 1_110_000_000, 1_110_000_000, _cdr_odom(1, 110_000_000, 0.0)),
    ])
    assert r4["held_speed_count"] == 1 and r4["passed"] is False and "P10" in r4["failed_axioms"]

    # False-positive guard: expired 1.0 m @ 1.000s MUST NOT pair with fast 2.1 m/s @ 1.110s!
    r_fp = _run("r6_fp", [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [1.0])),
        (2, 0, 1_090_000_000, 1_090_000_000, _cdr_odom(1, 90_000_000, 0.5)),
        (2, 1, 1_110_000_000, 1_110_000_000, _cdr_odom(1, 110_000_000, 2.1)),
    ])
    assert r_fp["held_clearance_count"] == 1 and r_fp["passed"] is True


def test_r7_new1_new2_new3_exact_ts_order_invariance_and_nan_reset(tmp_path: Path) -> None:
    schemas = [(1, "sensor_msgs/msg/LaserScan", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")]
    chans = [(1, 1, "/scan", "cdr"), (2, 2, "/odom", "cdr")]

    def _run(name: str, msgs: list[tuple[int, int, int, int, bytes]]) -> dict:
        p = tmp_path / f"{name}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, msgs))
        _, out, _ = mcp_server._invoke_cli(["audit", str(p), "--format", "json"])
        return json.loads(out)

    # R7-NEW-1: exact same ts_ns (1.090s) MUST NOT depend on arrival order!
    s8_1000 = (1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [8.0]))
    o2_1090 = (2, 0, 1_090_000_000, 1_090_000_000, _cdr_odom(1, 90_000_000, 2.0))
    s1_1090 = (1, 1, 1_090_000_000, 1_090_000_000, _cdr_laserscan(1, 90_000_000, [1.0]))
    for nm, order in (("r7_1_so", [s8_1000, s1_1090, o2_1090]), ("r7_1_os", [s8_1000, o2_1090, s1_1090])):
        r = _run(nm, order)
        assert r["held_clearance_count"] == 0 and r["passed"] is False and "P10" in r["failed_axioms"], nm

    o0_1000 = (2, 0, 1_000_000_000, 1_000_000_000, _cdr_odom(1, 0, 0.0))
    for nm, order in (("r7_1_sym_so", [o0_1000, s1_1090, o2_1090]), ("r7_1_sym_os", [o0_1000, o2_1090, s1_1090])):
        r = _run(nm, order)
        assert r["held_speed_count"] == 0 and r["passed"] is False and "P10" in r["failed_axioms"], nm

    # R7-NEW-2: 1.010s exact pair MUST stay separate from 1.000s safe reading in BOTH orders & directions!
    s1_1010 = (1, 1, 1_010_000_000, 1_010_000_000, _cdr_laserscan(1, 10_000_000, [1.0]))
    o2_1010 = (2, 0, 1_010_000_000, 1_010_000_000, _cdr_odom(1, 10_000_000, 2.0))
    for nm, order in (("r7_2_so", [s8_1000, s1_1010, o2_1010]), ("r7_2_os", [s8_1000, o2_1010, s1_1010])):
        r = _run(nm, order)
        assert r["passed"] is False and "P10" in r["failed_axioms"], nm
    for nm, order in (("r7_2_sym_so", [o0_1000, s1_1010, o2_1010]), ("r7_2_sym_os", [o0_1000, o2_1010, s1_1010])):
        r = _run(nm, order)
        assert r["passed"] is False and "P10" in r["failed_axioms"], nm

    # R7-NEW-3: NaN clearance reset MUST NOT resurrect 1.23 m onto 1.020s OR simultaneous 1.090s speed!
    s123_1000 = (1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [1.23]))
    snan_1010 = (1, 1, 1_010_000_000, 1_010_000_000, _cdr_laserscan(1, 10_000_000, [float("nan")]))
    o2_1020 = (2, 0, 1_020_000_000, 1_020_000_000, _cdr_odom(1, 20_000_000, 2.0))
    p_nan = tmp_path / "r7_3_seq.mcap"
    p_nan.write_bytes(_build_mcap(schemas, chans, [s123_1000, snan_1010, o2_1020]))
    parsed_nan = mcap_parser.parse_container_bytes(p_nan.read_bytes())
    f_1020 = [f for f in parsed_nan.clean_frames if f.get("timestamp_ns") == 1_020_000_000][0]
    assert "min_clearance_m" not in f_1020.get("sensor_state", {})
    r_nan = _run("r7_3_seq_audit", [s123_1000, snan_1010, o2_1020])
    assert r_nan["held_clearance_count"] == 0 and "P10" not in r_nan["failed_axioms"]

    snan_1090 = (1, 1, 1_090_000_000, 1_090_000_000, _cdr_laserscan(1, 90_000_000, [float("nan")]))
    for nm, order in (("r7_3_sim_os", [s123_1000, o2_1090, snan_1090]), ("r7_3_sim_so", [s123_1000, snan_1090, o2_1090])):
        p_sim = tmp_path / f"{nm}.mcap"
        p_sim.write_bytes(_build_mcap(schemas, chans, order))
        parsed_sim = mcap_parser.parse_container_bytes(p_sim.read_bytes())
        f_1090 = [f for f in parsed_sim.clean_frames if f.get("timestamp_ns") == 1_090_000_000][0]
        assert math.isnan(f_1090["sensor_state"]["min_clearance_m"]), nm
        assert parsed_sim.held_clearance_count == 0, nm


def _cdr_odom_full(sec: int, nsec: int, px: float, py: float, vx: float, az: float) -> bytes:
    """Build a valid ROS 2 CDR nav_msgs/msg/Odometry message with explicit pose & twist."""
    hdr = struct.pack("<iII", sec, nsec, 1) + b"\x00\x00\x00\x00"
    child = struct.pack("<I", 1) + b"\x00"
    body = hdr + child
    body = body + b"\x00" * ((8 - (len(body) % 8)) % 8)
    pose = struct.pack("<7d", px, py, 0.0, 0.0, 0.0, 0.0, 1.0) + struct.pack("<36d", *([0.0] * 36))
    twist = struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, az) + struct.pack("<36d", *([0.0] * 36))
    return b"\x00\x01\x00\x00" + body + pose + twist


def test_r8_new1_lidar_healthy_logical_and_all_6_permutations(tmp_path: Path) -> None:
    """R8-NEW-1: simultaneous normal + NaN LaserScan MUST yield lidar_healthy=False in all arrival orders."""
    import itertools

    schemas = [(1, "sensor_msgs/msg/LaserScan", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")]
    chans = [
        (1, 1, "/scan", "cdr"),
        (2, 1, "/rear", "cdr"),
        (3, 2, "/odom", "cdr"),
    ]
    msgs = [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [1.0])),
        (2, 0, 1_000_000_000, 1_000_000_000, _cdr_laserscan(1, 0, [float("nan")])),
        (3, 0, 1_000_000_000, 1_000_000_000, _cdr_odom_full(1, 0, 0.0, 0.0, 2.0, 0.0)),
    ]
    for i, perm in enumerate(itertools.permutations(msgs)):
        p = tmp_path / f"r8_1_{i}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, list(perm)))
        parsed = mcap_parser.parse_container_bytes(p.read_bytes())
        assert len(parsed.clean_frames) == 1
        fr = parsed.clean_frames[0]
        assert math.isnan(fr["sensor_state"]["min_clearance_m"]), f"perm {i}"
        assert fr["sensor_state"]["lidar_healthy"] is False, f"perm {i}"
        assert fr["navigation"]["ego_speed_mps"] == 2.0, f"perm {i}"


def test_r8_new2_dual_odometry_and_twist_order_invariant(tmp_path: Path) -> None:
    """R8-NEW-2: simultaneous dual Odometry (+ Twist) must produce identical pose, speed, and angular_z in all 6 orders."""
    import itertools

    schemas = [
        (1, "nav_msgs/msg/Odometry", "ros2msg"),
        (2, "geometry_msgs/msg/Twist", "ros2msg"),
    ]
    chans = [
        (1, 1, "/odom", "cdr"),
        (2, 1, "/odom2", "cdr"),
        (3, 2, "/cmd_vel", "cdr"),
    ]
    msgs = [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_odom_full(1, 0, 10.0, 1.5, 2.0, 1.0)),
        (2, 0, 1_000_000_000, 1_000_000_000, _cdr_odom_full(1, 0, 20.0, 9.5, 0.0, -1.0)),
        (3, 0, 1_000_000_000, 1_000_000_000, _cdr_twist(3.0, 0.0, -1.0)),
    ]
    results = []
    for i, perm in enumerate(itertools.permutations(msgs)):
        p = tmp_path / f"r8_2_{i}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, list(perm)))
        parsed = mcap_parser.parse_container_bytes(p.read_bytes())
        assert len(parsed.clean_frames) == 1
        nav = parsed.clean_frames[0]["navigation"]
        results.append(nav)
        assert nav["ego_speed_mps"] == 3.0, f"perm {i}"
        # Pose stays paired with winning Odometry source (/odom: speed 2.0 > 0.0)
        assert nav["pose_x_m"] == 10.0 and nav["pose_y_m"] == 1.5, f"perm {i}: {nav}"
        # Equal-magnitude angular_z tie (+1.0 vs -1.0) deterministically resolves to +1.0
        assert nav["angular_z_rps"] == 1.0, f"perm {i}: {nav}"
    for r in results[1:]:
        assert r == results[0]

    # Fail-closed guard: NaN pose MUST win over a higher-speed finite pose in BOTH arrival orders!
    nan_pose_msgs = [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_odom_full(1, 0, 10.0, 1.5, 5.0, 0.0)),
        (2, 0, 1_000_000_000, 1_000_000_000, _cdr_odom_full(1, 0, float("nan"), 0.0, 0.0, 0.0)),
    ]
    for label, order in (("fin_then_nan", nan_pose_msgs), ("nan_then_fin", list(reversed(nan_pose_msgs)))):
        p = tmp_path / f"r8_2_nan_{label}.mcap"
        p.write_bytes(_build_mcap(schemas[:1], chans[:2], order))
        parsed = mcap_parser.parse_container_bytes(p.read_bytes())
        nav = parsed.clean_frames[0]["navigation"]
        assert math.isnan(nav["pose_x_m"]), f"{label}: {nav}"
        assert nav["ego_speed_mps"] == 5.0, f"{label}: {nav}"


def test_multi_episode_parquet_clock_rate_and_intra_episode_regression() -> None:
    """Multi-episode logs with per-episode timestamp resets report true Hz, while intra-episode reversals still fail."""
    from worldflux_cli.comparison import RecordingContext, summarize_clock
    from worldflux_cli.evaluator import TimelineSample

    timeline: list[TimelineSample] = []
    for ep in range(3):
        for fi in range(30):
            timeline.append(
                TimelineSample(
                    tick=float(ep * 30 + fi),
                    clearance_m=2.0,
                    speed_mps=0.0,
                    glare=False,
                    collision=False,
                    stamp=fi / 30.0,
                    stamp_unit="",
                    episode=ep,
                )
            )
    clk = summarize_clock(timeline, RecordingContext())
    assert clk.backwards == 0
    assert clk.repeated == 0
    assert clk.span == pytest.approx(3 * 29 / 30.0, rel=1e-6)
    assert clk.rate == pytest.approx(30.0, rel=1e-6)

    # Inject a genuine intra-episode backwards timestamp jump inside episode 1
    bad_timeline = list(timeline)
    idx_bad = 30 + 10
    bad_timeline[idx_bad] = TimelineSample(
        tick=float(idx_bad),
        clearance_m=2.0,
        speed_mps=0.0,
        glare=False,
        collision=False,
        stamp=5.0 / 30.0,
        stamp_unit="",
        episode=1,
    )
    bad_clk = summarize_clock(bad_timeline, RecordingContext())
    assert bad_clk.backwards == 1


def _mcap_rec(op: int, payload: bytes) -> bytes:
    return struct.pack("<BQ", op, len(payload)) + payload


def _mcap_bstr(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _build_mcap_with_summary(
    *,
    data_schemas: list[tuple[int, str, str]],
    data_channels: list[tuple[int, int, str, str]],
    messages: list[tuple[int, int, int, int, bytes]],
    summary_schemas: list[tuple[int, str, str]],
    summary_channels: list[tuple[int, int, str, str]],
    stats_schema_count: int | None = None,
    stats_channel_count: int | None = None,
    stats_channel_counts: dict[int, int] | None = None,
) -> bytes:
    import zlib

    def _srec(sid: int, name: str, enc: str) -> bytes:
        return _mcap_rec(3, struct.pack("<H", sid) + _mcap_bstr(name.encode()) + _mcap_bstr(enc.encode()) + _mcap_bstr(b""))

    def _crec(cid: int, sid: int, topic: str, enc: str) -> bytes:
        return _mcap_rec(4, struct.pack("<HH", cid, sid) + _mcap_bstr(topic.encode()) + _mcap_bstr(enc.encode()) + struct.pack("<I", 0))

    header = _mcap_rec(1, _mcap_bstr(b"") + _mcap_bstr(b"test-rosbag2"))
    data_body = header
    for s in data_schemas:
        data_body += _srec(*s)
    for c in data_channels:
        data_body += _crec(*c)
    msg_counts: dict[int, int] = {}
    first_ts = None
    last_ts = 0
    for cid, seq, log_ns, pub_ns, body in messages:
        data_body += _mcap_rec(5, struct.pack("<HIQQ", cid, seq, log_ns, pub_ns) + body)
        msg_counts[cid] = msg_counts.get(cid, 0) + 1
        first_ts = log_ns if first_ts is None else min(first_ts, log_ns)
        last_ts = max(last_ts, log_ns)
    raw = mcap_parser.MCAP_MAGIC + data_body
    data_crc = zlib.crc32(raw)
    raw += _mcap_rec(15, struct.pack("<I", data_crc))
    summary_start = len(raw)
    summary_body = b""
    for s in summary_schemas:
        summary_body += _srec(*s)
    for c in summary_channels:
        summary_body += _crec(*c)
    cmap_items = stats_channel_counts if stats_channel_counts is not None else msg_counts
    cmap_bytes = b"".join(struct.pack("<HQ", k, v) for k, v in cmap_items.items())
    sch_cnt = len(data_schemas) if stats_schema_count is None else stats_schema_count
    ch_cnt = len(data_channels) if stats_channel_count is None else stats_channel_count
    stats_payload = struct.pack(
        "<QHIIIIQQ",
        len(messages),
        sch_cnt,
        ch_cnt,
        0,
        0,
        0,
        first_ts or 0,
        last_ts,
    ) + struct.pack("<I", len(cmap_bytes)) + cmap_bytes
    summary_body += _mcap_rec(11, stats_payload)
    footer_prefix = struct.pack("<QQ", summary_start, 0)
    sum_crc = zlib.crc32(summary_body + struct.pack("<BQ", 2, 20) + footer_prefix)
    footer = _mcap_rec(2, footer_prefix + struct.pack("<I", sum_crc))
    return raw + summary_body + footer + mcap_parser.MCAP_MAGIC


def test_mcap_summary_only_zero_message_channels_and_tamper_guards() -> None:
    """Valid rosbag2 summary-only 0-message schemas/channels pass; tampered summary digests/counts fail closed."""
    msg_body = b'{"ego_speed_mps":0.5,"nearest_human_dist_m":2.0}'
    # Case 1: Valid rosbag2-style stats (counts active data schemas/channels)
    valid_rosbag2 = _build_mcap_with_summary(
        data_schemas=[(2, "worldflux.state", "jsonschema")],
        data_channels=[(2, 2, "/state", "json")],
        messages=[(2, 0, 1_000_000_000, 1_000_000_000, msg_body)],
        summary_schemas=[(1, "rcl_interfaces/msg/Log", "ros2msg"), (2, "worldflux.state", "jsonschema")],
        summary_channels=[(1, 1, "/rosout", "cdr"), (2, 2, "/state", "json")],
        stats_schema_count=1,
        stats_channel_count=1,
        stats_channel_counts={2: 1},
    )
    ch = mcap_parser.inspect_mcap_channels(valid_rosbag2)
    assert list(ch.keys()) == [2] and ch[2].decoded_messages == 1

    # Case 2: Valid total-count stats (counts summary schemas/channels too, including explicit 0-msg entry)
    valid_total = _build_mcap_with_summary(
        data_schemas=[(2, "worldflux.state", "jsonschema")],
        data_channels=[(2, 2, "/state", "json")],
        messages=[(2, 0, 1_000_000_000, 1_000_000_000, msg_body)],
        summary_schemas=[(1, "rcl_interfaces/msg/Log", "ros2msg"), (2, "worldflux.state", "jsonschema")],
        summary_channels=[(1, 1, "/rosout", "cdr"), (2, 2, "/state", "json")],
        stats_schema_count=2,
        stats_channel_count=2,
        stats_channel_counts={1: 0, 2: 1},
    )
    assert mcap_parser.inspect_mcap_channels(valid_total)[2].decoded_messages == 1

    # Tamper A: Conflicting digest on data schema in summary -> MUST FAIL
    tamper_schema = _build_mcap_with_summary(
        data_schemas=[(2, "worldflux.state", "jsonschema")],
        data_channels=[(2, 2, "/state", "json")],
        messages=[(2, 0, 1_000_000_000, 1_000_000_000, msg_body)],
        summary_schemas=[(2, "worldflux.TAMPERED", "jsonschema")],
        summary_channels=[(2, 2, "/state", "json")],
    )
    with pytest.raises(ValueError, match="MCAP"):
        mcap_parser.inspect_mcap_channels(tamper_schema)

    # Tamper B: Duplicate conflicting summary-only schema ID -> MUST FAIL
    tamper_dup_sum = _build_mcap_with_summary(
        data_schemas=[(2, "worldflux.state", "jsonschema")],
        data_channels=[(2, 2, "/state", "json")],
        messages=[(2, 0, 1_000_000_000, 1_000_000_000, msg_body)],
        summary_schemas=[(1, "rcl_interfaces/msg/Log", "ros2msg"), (1, "rcl_interfaces/msg/Evil", "ros2msg"), (2, "worldflux.state", "jsonschema")],
        summary_channels=[(1, 1, "/rosout", "cdr"), (2, 2, "/state", "json")],
    )
    with pytest.raises(ValueError, match="MCAP"):
        mcap_parser.inspect_mcap_channels(tamper_dup_sum)

    # Tamper C: Summary-only channel referencing undeclared schema -> MUST FAIL
    tamper_undef_ref = _build_mcap_with_summary(
        data_schemas=[(2, "worldflux.state", "jsonschema")],
        data_channels=[(2, 2, "/state", "json")],
        messages=[(2, 0, 1_000_000_000, 1_000_000_000, msg_body)],
        summary_schemas=[(2, "worldflux.state", "jsonschema")],
        summary_channels=[(9, 99, "/ghost", "cdr"), (2, 2, "/state", "json")],
    )
    with pytest.raises(ValueError, match="MCAP"):
        mcap_parser.inspect_mcap_channels(tamper_undef_ref)

    # Tamper D: Summary Statistics claim nonzero count for 0-message summary-only channel -> MUST FAIL
    tamper_stats = _build_mcap_with_summary(
        data_schemas=[(2, "worldflux.state", "jsonschema")],
        data_channels=[(2, 2, "/state", "json")],
        messages=[(2, 0, 1_000_000_000, 1_000_000_000, msg_body)],
        summary_schemas=[(1, "rcl_interfaces/msg/Log", "ros2msg"), (2, "worldflux.state", "jsonschema")],
        summary_channels=[(1, 1, "/rosout", "cdr"), (2, 2, "/state", "json")],
        stats_channel_counts={1: 5, 2: 1},
    )
    with pytest.raises(ValueError, match="MCAP"):
        mcap_parser.inspect_mcap_channels(tamper_stats)


def test_inspect_onnx_and_budget_fail_on_nan_weights(tmp_path: Path) -> None:
    """inspect-onnx --fail-on any-issue and check-onnx-budget --fail-on over-budget exit rc=2 on NaN weights."""
    def _varint(n: int) -> bytes:
        out = bytearray()
        while n >= 0x80:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        out.append(n)
        return bytes(out)

    def _pb_bytes(field_no: int, data: bytes) -> bytes:
        return _varint((field_no << 3) | 2) + _varint(len(data)) + data

    def _pb_varint(field_no: int, val: int) -> bytes:
        return _varint((field_no << 3) | 0) + _varint(val)

    def _make_onnx(val: float) -> bytes:
        raw = struct.pack("<4f", val, 1.0, 2.0, 3.0)
        tensor = _pb_varint(1, 2) + _pb_varint(1, 2) + _pb_varint(2, 1) + _pb_bytes(8, b"w") + _pb_bytes(9, raw)
        sh_x = _pb_bytes(1, _pb_varint(1, 1)) + _pb_bytes(1, _pb_varint(1, 2))
        vi_x = _pb_bytes(1, b"x") + _pb_bytes(2, _pb_bytes(1, _pb_varint(1, 1) + _pb_bytes(2, sh_x)))
        node = _pb_bytes(1, b"x") + _pb_bytes(1, b"w") + _pb_bytes(2, b"y") + _pb_bytes(4, b"MatMul")
        graph = _pb_bytes(1, node) + _pb_bytes(2, b"g") + _pb_bytes(5, tensor) + _pb_bytes(11, vi_x)
        return _pb_varint(1, 8) + _pb_bytes(7, graph)

    good = tmp_path / "good.onnx"
    bad = tmp_path / "bad_nan.onnx"
    good.write_bytes(_make_onnx(1.25))
    bad.write_bytes(_make_onnx(float("nan")))

    assert cli.run_cli(["inspect-onnx", str(good), "--fail-on", "any-issue", "--format", "json"]) == 0
    assert cli.run_cli(["inspect-onnx", str(bad), "--fail-on", "any-issue", "--format", "json"]) == 2
    assert cli.run_cli(["check-onnx-budget", str(good), "--hardware", "orin-nano", "--hz", "20", "--fail-on", "over-budget", "--format", "json"]) == 0
    assert cli.run_cli(["check-onnx-budget", str(bad), "--hardware", "orin-nano", "--hz", "20", "--fail-on", "over-budget", "--format", "json"]) == 2


def test_r9_new1_multi_episode_self_diff_trailing_single_frame() -> None:
    """R9-NEW-1: multi-episode self-diff (including 30/30/1 trailing single-frame ep) must stay COMPARABLE with full window."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import io
    from worldflux_cli.evaluator import assess_comparability, audit_bytes

    def _make_parquet(counts: list[int]) -> bytes:
        ep_col, fi_col, ts_col, act_col, st_col = [], [], [], [], []
        for ep, n in enumerate(counts):
            for fi in range(n):
                ep_col.append(ep)
                fi_col.append(fi)
                ts_col.append(fi / 30.0)
                act_col.append([0.1, 0.2, 0.3])
                st_col.append([0.1, 0.2, 0.3])
        tbl = pa.table(
            {
                "episode_index": ep_col,
                "frame_index": fi_col,
                "timestamp": ts_col,
                "action": act_col,
                "observation.state": st_col,
            }
        )
        buf = io.BytesIO()
        pq.write_table(tbl, buf)
        return buf.getvalue()

    for counts, expected_end in (([30, 30, 30], 2.966667), ([30, 30, 1], 2.0)):
        raw = _make_parquet(counts)
        rep = audit_bytes("multi.parquet", raw)
        assert rep.clock is not None
        assert rep.clock.start == 0.0
        assert rep.clock.end == pytest.approx(rep.clock.span, rel=1e-9)
        assert rep.clock.backwards == 0
        comp = assess_comparability(rep, rep)
        assert comp.status == "COMPARABLE", f"{counts}: {comp}"
        assert comp.compared_window_sec is not None
        assert comp.compared_window_sec[0] == 0.0
        assert comp.compared_window_sec[1] == pytest.approx(expected_end, abs=1e-4)


def test_r9_new2_non_finite_total_order_invariance(tmp_path: Path) -> None:
    """R9-NEW-2: NaN vs +Inf vs -Inf simultaneous Twist messages must merge deterministically (NaN > +Inf > -Inf)."""
    schemas = [(1, "geometry_msgs/msg/Twist", "ros2msg")]
    chans = [(1, 1, "/cmd1", "cdr"), (2, 1, "/cmd2", "cdr")]
    cases = [
        (float("nan"), float("inf"), "nan"),
        (float("-inf"), float("inf"), "posinf"),
        (float("nan"), float("-inf"), "nan"),
    ]
    for idx, (a, b, expected) in enumerate(cases):
        results = []
        for order_i, (x, y) in enumerate(((a, b), (b, a))):
            msgs = [
                (1, 0, 1_000_000_000, 1_000_000_000, _cdr_twist(0.0, 0.0, x)),
                (2, 0, 1_000_000_000, 1_000_000_000, _cdr_twist(0.0, 0.0, y)),
            ]
            p = tmp_path / f"r9_2_{idx}_{order_i}.mcap"
            p.write_bytes(_build_mcap(schemas, chans, msgs))
            parsed = mcap_parser.parse_container_bytes(p.read_bytes())
            az = parsed.clean_frames[0]["navigation"]["angular_z_rps"]
            results.append(az)
            if expected == "nan":
                assert math.isnan(az), f"{a},{b} order {order_i}: got {az}"
            elif expected == "posinf":
                assert math.isinf(az) and az > 0, f"{a},{b} order {order_i}: got {az}"
        # Both orders produce identical class (and exact equality for Inf)
        if expected != "nan":
            assert results[0] == results[1]
