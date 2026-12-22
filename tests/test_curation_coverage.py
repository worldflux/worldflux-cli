"""Coverage and fail-closed export regressions for dataset curation."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages/worldflux-cli/src"))
from worldflux_cli import cli, mcap_parser  # noqa: E402


def parquet(path, episodes):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [
        {
            "episode_index": episode,
            "frame_index": i,
            "timestamp": i / 30,
            "action": [i * 0.1],
            "observation.state": [i * 0.1],
        }
        for i, episode in enumerate(episodes)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(cli, "_MAX_DIR_FRAMES", 5)
    monkeypatch.setattr(mcap_parser, "MAX_PARQUET_ROWS", 5)


def load(path):
    return cli._load_frames_and_meta_from_path(path, capture_coverage=True)[3]["coverage"]


def test_exact_limit_complete_and_split_episode_flag(tmp_path, small_limit):
    path = tmp_path / "frames.parquet"
    parquet(path, [0, 0, 0, 1, 1])
    c = load(path)
    assert (c["status"], c["loaded_rows"], c["total_rows"]) == ("complete", 5, 5)
    assert not c["last_episode_may_be_partial"]
    parquet(path, [0, 0, 0, 1, 1, 1])
    c = load(path)
    assert (c["status"], c["loaded_rows"], c["total_rows"]) == ("partial", 5, 6)
    assert c["files"][0]["boundary_splits_episode"] is True
    assert c["last_episode_may_be_partial"]
    parquet(path, [0, 0, 0, 1, 1, 2])
    c = load(path)
    assert c["files"][0]["boundary_splits_episode"] is False
    assert not c["last_episode_may_be_partial"]


def test_multi_file_complete_and_global_cap(tmp_path, small_limit):
    parquet(tmp_path / "file-000.parquet", [0, 0, 0])
    parquet(tmp_path / "file-001.parquet", [1, 1])
    c = load(tmp_path)
    assert (c["status"], c["total_rows"], c["loaded_rows"]) == ("complete", 5, 5)
    parquet(tmp_path / "file-001.parquet", [1, 1, 1, 1])
    parquet(tmp_path / "file-002.parquet", [2, 2])
    c = load(tmp_path)
    assert (c["status"], c["total_rows"], c["loaded_rows"]) == ("partial", 9, 5)
    assert "directory_row_limit" in c["reasons"]
    assert [x["loaded_rows"] for x in c["files"]] == [3, 2, 0]
    assert c["files"][1]["boundary_splits_episode"] is True


def test_partial_export_refused_and_existing_file_preserved(tmp_path, small_limit, capsys):
    path = tmp_path / "frames.parquet"
    parquet(path, [0, 0, 0, 1, 1, 1])
    dest = tmp_path / "clean.jsonl"
    dest.write_text("preserve me", encoding="utf8")
    code = cli.main(["curate", str(path), "--json", "--export-clean", str(dest)])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert code != 0 and report["clean_export_blocked"]
    assert report["coverage"]["status"] == "partial"
    assert "refused" in captured.err
    assert dest.read_text(encoding="utf8") == "preserve me"
    code = cli.main(["curate", str(path), "--json", "--fail-on-issues"])
    assert code != 0 and json.loads(capsys.readouterr().out)["coverage"]["total_rows"] == 6


def test_other_formats_complete_and_truncated_unknown_total(tmp_path, small_limit, monkeypatch):
    path = tmp_path / "frames.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "action": [i * 0.1],
                    "observation.state": [i * 0.1],
                }
            )
            + "\n"
            for i in range(5)
        ),
        encoding="utf8",
    )
    monkeypatch.setattr(mcap_parser, "MAX_FRAMES", 5)
    c = load(path)
    assert (c["status"], c["loaded_rows"], c["total_rows"]) == ("complete", 5, 5)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps({"episode_index": 1, "action": [1.0]}) + "\n")
    c = load(path)
    assert c["status"] == "partial" and c["total_rows"] is None


def test_real_250001_parquet_regression():
    path = ROOT / ".tmp/market-20261220/test-250001.parquet"
    if not path.is_file():
        pytest.skip("Optional locally cached 250,001-row fixture unavailable")
    c = load(path)
    assert (c["status"], c["loaded_rows"], c["total_rows"]) == ("partial", 250000, 250001)
    assert c["files"][0]["boundary_splits_episode"] is False


def test_chunk_audit_partial_does_not_claim_full_pass(tmp_path, small_limit, capsys):
    path = tmp_path / "frames.parquet"
    parquet(path, [0, 0, 0, 1, 1, 1])
    code = cli.main(["chunk-audit", str(path), "--json", "--fail-on-issues"])
    report = json.loads(capsys.readouterr().out)
    assert code != 0
    assert report["coverage"]["status"] == "partial"
    assert report["severity"] == "NOT_EVALUATED" and report["passed"] is False
    assert report["chunk_audit_sha256_scope"] == "loaded_prefix"


def test_complete_curate_digest_remains_unchanged(tmp_path, small_limit, capsys):
    path = tmp_path / "frames.parquet"
    parquet(path, [0, 0, 0, 1, 1])
    frames, name, digest, _ = cli._load_frames_and_meta_from_path(path, capture_coverage=True)
    expected = cli.curate_frames(frames, file_name=name, input_raw_sha256=digest)
    assert cli.main(["curate", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["coverage"]["status"] == "complete"
    assert report["curation_sha256_scope"] == "complete_input"
    assert report["curation_sha256"] == expected["curation_sha256"]


def test_report_cannot_share_clean_export_destination(tmp_path, small_limit):
    path = tmp_path / "frames.parquet"
    parquet(path, [0, 0, 0, 1, 1, 1])
    output = tmp_path / "same.jsonl"
    assert (
        cli.run_cli(["curate", str(path), "--out", str(output), "--export-clean", str(output)]) != 0
    )
    assert not output.exists()


def test_malformed_json_is_not_complete_coverage(tmp_path, small_limit):
    path = tmp_path / "frames.jsonl"
    path.write_text('{"episode_index": 0, "action": [1.0]}\n{bad}\n', encoding="utf8")
    coverage = load(path)
    assert coverage["status"] == "partial"
    assert "corrupt_records" in coverage["reasons"]
    assert coverage["total_rows"] is None


def test_global_limit_at_file_boundary_may_split_an_episode(tmp_path, small_limit):
    parquet(tmp_path / "file-000.parquet", [0, 0, 0, 0, 0])
    parquet(tmp_path / "file-001.parquet", [0, 0])
    coverage = load(tmp_path)
    assert coverage["status"] == "partial"
    assert (coverage["loaded_rows"], coverage["total_rows"]) == (5, 7)
    assert coverage["last_episode_may_be_partial"]
    assert coverage["files"][1]["boundary_splits_episode"] is None


def test_partial_alone_fails_strict_without_other_findings(
    tmp_path, small_limit, monkeypatch, capsys
):
    path = tmp_path / "frames.parquet"
    parquet(path, [0, 0, 0, 0, 0, 1])
    monkeypatch.setattr(
        cli,
        "curate_frames",
        lambda *args, **kwargs: {
            "quarantine_episode_indices": [],
            "zero_variance_action_dims": [],
            "zero_variance_state_dims": [],
            "nan_inf_count": 0,
            "calibration_drift": {"verdict": "ok"},
            "dataset_checks": {"error_count": 0},
            "curation_sha256": "prefix-digest",
        },
    )
    assert cli.main(["curate", str(path), "--json", "--fail-on-issues"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["overall_status"] == "INCOMPLETE"
    assert report["curation_sha256"] == "prefix-digest"
    assert report["curation_sha256_scope"] == "loaded_prefix"


def test_rows_without_action_are_not_silently_curated(tmp_path, capsys):
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        '{"episode_index": 0, "action": [0.1]}\n{"episode_index": 0, "timestamp": 1}\n',
        encoding="utf8",
    )
    clean = tmp_path / "clean.jsonl"
    assert cli.main(["curate", str(path), "--json", "--export-clean", str(clean)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["coverage"]["status"] == "partial"
    assert report["coverage"]["rows_without_action"] == 1
    assert "rows_without_action" in report["coverage"]["reasons"]
    assert report["curation_sha256_scope"] == "complete_input_action_subset"
    assert not clean.exists()
