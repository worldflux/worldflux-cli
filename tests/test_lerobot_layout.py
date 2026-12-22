"""Independent LeRobot v3 writer and shard/episode join regressions."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from worldflux_cli import cli, lerobot_audit, lerobot_layout

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _dataset(root: Path, *, camera=False):
    info = {
        "codebase_version": "v3.0",
        "total_episodes": 3,
        "total_frames": 60,
        "fps": 10,
        "features": {},
    }
    groups = [[], []]
    metadata = []
    for episode in range(3):
        file = 0 if episode < 2 else 1
        row = {
            "episode_index": episode,
            "length": 20,
            "data/chunk_index": 0,
            "data/file_index": file,
            "dataset_from_index": episode * 20,
            "dataset_to_index": episode * 20 + 20,
        }
        if camera:
            info["features"]["observation.images.front"] = {"dtype": "video"}
            prefix = "videos/observation.images.front/"
            row.update(
                {
                    prefix + "chunk_index": 0,
                    prefix + "file_index": 0,
                    prefix + "from_timestamp": float(episode * 2),
                    prefix + "to_timestamp": float(episode * 2 + 2),
                }
            )
        metadata.append(row)
        for i in range(20):
            groups[file].append(
                {
                    "episode_index": episode,
                    "frame_index": i,
                    "timestamp": i / 10,
                    "index": episode * 20 + i,
                    "action": [i / 20, episode / 10 + i / 10],
                    "observation.state": [i / 20, episode / 10 + i / 10],
                }
            )
    directory = root / "data" / "chunk-000"
    directory.mkdir(parents=True)
    for file, records in enumerate(groups):
        pq.write_table(
            pa.Table.from_pylist(records), directory / f"file-{file:03d}.parquet", row_group_size=9
        )
    table = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table.parent.mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf8")
    pq.write_table(pa.Table.from_pylist(metadata), table)
    return table, metadata


def _run(root, capsys, *extra, video=False):
    args = ["curate", str(root), "--fail-on-issues", "--json", *extra]
    if not video:
        args.append("--no-video")
    code = cli.run_cli(args)
    output = capsys.readouterr()
    assert code in (0, 1), output.err
    result = json.loads(output.out)
    return code, result, result["dataset_checks"]["episode_layout"]


def _camera(root):
    video = root / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4"
    video.parent.mkdir(parents=True)
    return video


def test_v3_references_and_missing_video(tmp_path, capsys):
    root = tmp_path / "source"
    table, _ = _dataset(root, camera=True)
    code, report, layout = _run(root, capsys)
    assert code == 1 and layout["status"] == "FAIL"
    assert layout["issues"] == {"missing_video_shard": 3}
    assert [e["episode_index"] for e in layout["examples"]] == [0, 1, 2]
    assert all(e["camera"] == "observation.images.front" for e in layout["examples"])
    assert report["lerobot_delete_command"] == ""
    _camera(root).touch()
    code, report, layout = _run(root, capsys)
    assert code == 0 and layout["status"] == "PASS" and layout["data_shards_checked"]
    assert layout["tables"] == layout["video_shards"] == 1 and layout["episodes"] == 3
    assert report["dataset_checks"]["video_check_status"] == "SKIPPED_BY_REQUEST"
    assert len(layout["metadata_sha256"]) == 64 and table.is_file()


@pytest.mark.parametrize(
    "change,kind",
    [
        ({"data/file_index": 0}, "data_pointer_mismatch"),
        ({"length": 19}, "episode_length_mismatch"),
        ({"dataset_from_index": 41}, "episode_range_mismatch"),
        ({"episode_index": 1}, "duplicate_episode_metadata"),
        ({"data/chunk_index": -1}, "invalid_data_pointer"),
    ],
)
def test_v3_inconsistent_metadata_cannot_overwrite_clean_output(tmp_path, capsys, change, kind):
    root = tmp_path / "source"
    table, rows = _dataset(root)
    rows[2].update(change)
    pq.write_table(pa.Table.from_pylist(rows), table)
    dest = tmp_path / "clean.jsonl"
    dest.write_text("preserve", encoding="utf8")
    code, report, layout = _run(root, capsys, "--export-clean", str(dest))
    assert code == 1 and layout["status"] == "FAIL"
    assert layout["issues"][kind] == 1
    example = next(e for e in layout["examples"] if e["kind"] == kind)
    assert example["metadata"] == "meta/episodes/chunk-000/file-000.parquet"
    assert example["row"] == 2
    if kind == "data_pointer_mismatch":
        assert example["declared"] == "data/chunk-000/file-000.parquet"
        assert example["observed"] == ["data/chunk-000/file-001.parquet"]
    assert report["lerobot_delete_command"] == ""
    assert report["clean_export_blocked"] and dest.read_text(encoding="utf8") == "preserve"


@pytest.mark.parametrize(
    "case", ["missing", "unreadable", "byte_limit", "row_limit", "partial", "bad_path"]
)
def test_v3_incomplete_checks_never_gate_as_clean(tmp_path, capsys, monkeypatch, case):
    root = tmp_path / "source"
    table, _ = _dataset(root)
    if case == "missing":
        table.unlink()
    elif case == "unreadable":
        table.write_bytes(b"PAR1brokenPAR1")
    elif case == "byte_limit":
        monkeypatch.setattr(lerobot_layout, "_MAX_META_BYTES", 1)
    elif case == "row_limit":
        monkeypatch.setattr(lerobot_layout, "_MAX_META_ROWS", 2)
    elif case == "partial":
        monkeypatch.setattr(cli, "_MAX_DIR_FRAMES", 40)
    elif case == "bad_path":
        path = root / "meta" / "info.json"
        info = json.loads(path.read_text(encoding="utf8"))
        info["data_path"] = "../outside"
        path.write_text(json.dumps(info), encoding="utf8")
    output = tmp_path / "clean.jsonl"
    code, report, layout = _run(root, capsys, "--export-clean", str(output))
    assert code == 1 and layout["status"] == report["overall_status"] == "INCOMPLETE"
    assert report["coverage"]["status"] == "partial"
    assert not report["dataset_checks"]["passed"]
    assert not output.exists() and report["clean_export_blocked"]
    if case == "partial":
        assert layout["issues"] == {"partial_frame_coverage": 1}


@pytest.mark.parametrize("mode", ["curate", "chunk-audit"])
def test_outputs_cannot_replace_sources_or_metadata(tmp_path, capsys, mode):
    root = tmp_path / "source"
    table, _ = _dataset(root)
    shard = root / "data" / "chunk-000" / "file-000.parquet"
    for source, output in ((shard, shard), (root, shard), (root, table)):
        original = output.read_bytes()
        assert cli.run_cli([mode, str(source), "--out", str(output)]) == 2
        assert "replace an input" in capsys.readouterr().err
        assert output.read_bytes() == original


def test_v3_shared_camera_bounds_are_half_open():
    spans = [(0, 0.0, 2.0), (1, 2.0, 4.0), (2, 4.0, 6.0)]
    assert lerobot_audit._affected_episodes(spans, [(2.0, 4.0)], None) == [1]
    assert lerobot_audit._affected_episodes(spans, [(1.95, 2.05)], None) == [0, 1]
    assert lerobot_audit._affected_episodes(spans, [(4.1, 5.0), (0.2, 0.3)], None) == [0, 2]
    assert lerobot_audit._parse_episode_from_video_name(Path("file-000.mp4")) is None
    assert lerobot_audit._parse_episode_from_video_name(Path("episode_000003.mp4")) == 3


def test_v3_shared_mp4_only_flags_affected_episode(tmp_path, capsys):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("Optional ffmpeg/ffprobe integration")
    root = tmp_path / "source"
    _dataset(root, camera=True)
    video = _camera(root)
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x96:rate=10:duration=6",
            "-vf",
            "drawbox=color=black:t=fill:enable='between(t,2.2,3.6)'",
            "-c:v",
            "mpeg4",
            str(video),
        ],
        check=True,
        timeout=15,
        capture_output=True,
    )
    code, report, layout = _run(root, capsys, video=True)
    assert layout["status"] == "PASS" and code == 1
    assert report["quarantine_episode_indices"] == [1]
    video_finding = next(f for f in report["dataset_checks"]["findings"] if f["code"] == "LR08")
    black = next(e for e in video_finding["examples"] if e["kind"] == "black_video_segment")
    assert black["episode_indices"] == [1] and 2 <= black["intervals_s"][0][0] < 4
    assert all(e["kind"] != "frame_count_mismatch" for e in video_finding["examples"])
