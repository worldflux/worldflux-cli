"""Independent v3 statistics writer and checks for narrow numerical claims."""

from __future__ import annotations

from ctypes import c_float
import json
import math
from statistics import fmean, pstdev

import pytest

from worldflux_cli import cli, lerobot_episode_stats as stats, lerobot_layout

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _single(x):
    return c_float(x).value


def _moments(values, mode):
    if mode == "input_cast":
        values = list(map(_single, values))
    if mode in ("cast", "input_cast"):
        return _single(fmean(values)), _single(pstdev(values))
    if mode == "stable":
        return fmean(values), pstdev(values)
    total = c_float()
    for v in values:
        total.value += _single(v)
    mu = _single(total.value / len(values))
    total.value = 0
    for v in values:
        error = _single(_single(v) - mu)
        total.value += _single(error * error)
    return mu, _single(math.sqrt(_single(total.value / len(values))))


def _fixture(root, mode="ordered", *, episodes=4, steps=48, width=4, state=False):
    frames, rows = [], []
    key = "observation.state" if state else "action"
    for ep in range(episodes):
        start = len(frames)
        for i in range(steps):
            values = [
                0.31 * math.sin((d + 1) * (i + ep * 2.1) / 11.0) + (i - steps / 2) / 125
                for d in range(width)
            ]
            if mode == "constant":
                values = [0.1] * width
            frames.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "index": len(frames),
                    "timestamp": i / 20,
                    "action": values,
                    key: list(values),
                }
            )
        row = {
            "episode_index": ep,
            "length": steps,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": start,
            "dataset_to_index": len(frames),
            f"stats/{key}/count": [steps],
        }
        for column in zip(*(frame[key] for frame in frames[start:])):
            mu, sigma = _moments(list(column), mode)
            for stat, value in (
                ("mean", mu),
                ("std", sigma),
                ("min", min(column)),
                ("max", max(column)),
            ):
                row.setdefault(f"stats/{key}/{stat}", []).append(value)
        rows.append(row)
    info = {
        "codebase_version": "v3.0",
        "fps": 20,
        "features": {key: {"shape": [width], "dtype": "float64"}},
        "total_episodes": episodes,
        "total_frames": len(frames),
    }
    table = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table.parent.mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    datafile = root / "data/chunk-000/file-000.parquet"
    datafile.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(frames), datafile, row_group_size=13, compression="snappy")
    _write(table, rows)
    return frames, rows, info, table


def _write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2, compression="gzip")


def _cli(root, capsys, *flags):
    code = cli.run_cli(["curate", str(root), "--no-video", "--json", *flags])
    streams = capsys.readouterr()
    assert code in (0, 1), streams.err
    report = json.loads(streams.out)
    return code, report, report["dataset_checks"]


def _findings(checks):
    return [f for f in checks["findings"] if f["metrics"].get("subtype") == "float32_provenance"]


def test_ordered_moments_are_review_only_and_keep_the_data(tmp_path, capsys):
    root, out = tmp_path / "private_location", tmp_path / "kept.jsonl"
    frames, _, _, _ = _fixture(root)
    code, report, checks = _cli(root, capsys, "--fail-on-issues", "--export-clean", str(out))
    assert code == 0 and report["verdict"] == "REVIEW"
    assert not report["quarantine_episode_indices"]
    assert len(out.read_text(encoding="utf-8").splitlines()) == len(frames)
    (finding,) = _findings(checks)
    assert (finding["code"], finding["severity"]) == ("LR02", "WARN")
    assert finding["metrics"]["max_absolute_error"] > 0
    assert finding["metrics"]["distinctive_axes"] >= 4
    assert len(finding["examples"]) <= 10
    ex = finding["examples"][0]
    assert ex["sample_count"] == 48 and ex["field"] == "action"
    assert ex["metadata_row"] == ex["episode_index"]
    assert ex["minimum_float32_steps"] >= 2
    assert ex["absolute_error"] == abs(ex["stored"] - ex["reference"])
    assert str(root) not in json.dumps(finding)
    assert _cli(root, capsys, "--fail-on-review")[0] == 1


@pytest.mark.parametrize("mode", ["stable", "cast", "input_cast", "constant"])
@pytest.mark.parametrize("state", [False, True])
def test_stable_and_final_cast_aggregates_are_not_attributed(tmp_path, capsys, mode, state):
    _fixture(tmp_path, mode, state=state)
    _, _, checks = _cli(tmp_path, capsys)
    assert not _findings(checks)
    assert checks["episode_statistics"]["status"] == "CHECKED"
    assert not checks["episode_statistics"]["review"]
    if mode == "constant":
        assert checks["episode_statistics"]["constant_axes"] == 16


def test_state_fixed_size_list_reordered_metadata_and_multiple_files(tmp_path, capsys):
    _, rows, _, path = _fixture(tmp_path, state=True)
    prefix = "stats/observation.state/"
    for row in rows:
        row[prefix + "count"] = row["length"]
    rows.reverse()
    for i in range(2):
        table = pa.Table.from_pylist(rows[i * 2 : i * 2 + 2])
        for key in ("mean", "std"):
            index = table.schema.get_field_index(prefix + key)
            array = pa.array(table.column(index).to_pylist(), pa.list_(pa.float32(), 4))
            table = table.set_column(index, prefix + key, array)
        pq.write_table(table, path.with_name(f"file-{i:03}.parquet"), row_group_size=1)
    _, _, checks = _cli(tmp_path, capsys)
    (finding,) = _findings(checks)
    assert checks["episode_statistics"]["checked_axes"] == 16
    assert finding["examples"][0]["field"] == "observation.state"
    assert finding["examples"][0]["episode_index"] == 3


@pytest.mark.parametrize("episodes,steps,width", [(1, 64, 8), (3, 12, 8), (2, 64, 1)])
def test_require_repeated_distinctive_evidence(tmp_path, capsys, episodes, steps, width):
    _fixture(tmp_path, episodes=episodes, steps=steps, width=width)
    assert not _findings(_cli(tmp_path, capsys)[2])


@pytest.mark.parametrize(
    "reason",
    [
        "count_mismatch",
        "extrema_mismatch",
        "statistics_shape_mismatch",
        "incomplete_statistics",
        "invalid_std",
        "unconfirmed_frame_order",
        "missing_or_invalid_frames",
    ],
)
def test_bad_or_incomplete_inputs_prevent_attribution(tmp_path, reason):
    frames, rows, info, path = _fixture(tmp_path)
    if reason == "count_mismatch":
        rows[-1]["stats/action/count"] = [47]
    elif reason == "extrema_mismatch":
        rows[-1]["stats/action/max"][0] += 1e-3
    elif reason == "statistics_shape_mismatch":
        rows[-1]["stats/action/mean"].pop()
    elif reason == "incomplete_statistics":
        rows[-1]["stats/action/std"][1] = None
    elif reason == "invalid_std":
        rows[-1]["stats/action/std"][1] = -0.1
    elif reason == "unconfirmed_frame_order":
        frames[-1]["frame_index"], frames[-2]["frame_index"] = 46, 47
    else:
        frames[-1]["action"][1] = math.inf
    _write(path, rows)
    layout = lerobot_layout.check_episode_layout(tmp_path, info, frames, None)
    report = layout.statistics.summary(layout.status)
    assert report["skipped"][reason] and not report["review"]


def test_unrelated_drift_and_individually_matching_means_do_not_qualify(tmp_path, capsys):
    _, rows, _, path = _fixture(tmp_path)
    for row in rows:
        row["stats/action/std"][0] += 0.01
    _write(path, rows)
    _, _, checks = _cli(tmp_path, capsys)
    assert not _findings(checks)
    assert checks["episode_statistics"]["distinctive_axes"] == 0


def test_material_episode_drift_is_reviewed_without_arithmetic_attribution(tmp_path, capsys):
    _, rows, _, path = _fixture(tmp_path, mode="stable")
    for row in rows:
        row["stats/action/mean"] = [x + 0.05 for x in row["stats/action/mean"]]
        row["stats/action/std"] = [x * 1.1 for x in row["stats/action/std"]]
    _write(path, rows)
    code, report, checks = _cli(tmp_path, capsys, "--fail-on-issues")
    assert code == 0 and report["verdict"] == "REVIEW"
    assert report["quarantine_episode_indices"] == [] and not _findings(checks)
    (finding,) = [
        f for f in checks["findings"] if f["metrics"].get("subtype") == "episode_moment_drift"
    ]
    assert finding["severity"] == "WARN" and finding["code"] == "LR02"
    assert finding["metrics"]["count"] == checks["episode_statistics"]["moment_drift_count"] == 32
    assert {x["stat"] for x in finding["examples"]} == {"mean", "std"}
    assert all(x["absolute_error"] > x["tolerance"] for x in finding["examples"])
    assert _cli(tmp_path, capsys, "--fail-on-review")[0] == 1


def test_common_rounding_of_small_moments_and_count_only_are_not_drift(tmp_path):
    frames, rows, info, path = _fixture(tmp_path, mode="stable")
    for frame in frames:
        frame["action"] = [value * 0.001 for value in frame["action"]]
    for row in rows:
        for label in ("mean", "std", "min", "max"):
            field = "stats/action/" + label
            row[field] = [x * 0.001 for x in row[field]]
            if label in ("mean", "std"):
                row[field] = [round(x, 3) for x in row[field]]
    _write(path, rows)
    layout = lerobot_layout.check_episode_layout(tmp_path, info, frames, None)
    assert layout.statistics.checked_axes == 16
    assert layout.statistics.drift_count == 0
    assert not layout.statistics.summary(layout.status)["review"]
    _write(
        path,
        [
            {k: v for k, v in row.items() if not k.startswith("stats/") or k.endswith("/count")}
            for row in rows
        ],
    )
    layout = lerobot_layout.check_episode_layout(tmp_path, info, frames, None)
    assert layout.statistics.skipped["incomplete_statistics"] == 4
    assert not layout.statistics.summary(layout.status)["review"]


def test_varying_statistics_coverage_across_shards_suppresses_review(tmp_path, capsys):
    _, rows, _, path = _fixture(tmp_path)
    _write(path, rows[:3])
    _write(
        path.with_name("file-001.parquet"),
        [{k: v for k, v in rows[3].items() if not k.startswith("stats/")}],
    )
    _, _, checks = _cli(tmp_path, capsys)
    assert checks["episode_statistics"]["status"] == "NOT_COMPARABLE"
    assert checks["episode_statistics"]["skipped"] == {"incomplete_statistics_shards": 1}
    assert not _findings(checks)


@pytest.mark.parametrize("limit", ["_MAX_STATS_BYTES", "_MAX_FRAME_VALUES"])
def test_budget_limits_block_export_and_cannot_expose_partial_findings(
    tmp_path, capsys, monkeypatch, limit
):
    root = tmp_path / "source"
    _fixture(root)
    monkeypatch.setattr(stats, limit, 1)
    dest = tmp_path / "existing.jsonl"
    dest.write_bytes(b"retain")
    code, report, checks = _cli(root, capsys, "--export-clean", str(dest))
    assert code == 1 and report["overall_status"] == "INCOMPLETE"
    assert report["clean_export_blocked"] and dest.read_bytes() == b"retain"
    assert not _findings(checks)


def test_per_row_width_limit_catches_outlier_below_group_average_limit(tmp_path):
    frames, rows, info, path = _fixture(tmp_path)
    rows[0]["stats/action/mean"] = [1.0] * (stats._MAX_WIDTH + 1)
    _write(path, rows)
    layout = lerobot_layout.check_episode_layout(tmp_path, info, frames, None)
    assert layout.status == "INCOMPLETE"
    assert layout.issues == {"episode_statistics_vector_width_limit": 1}


def test_metadata_projection_ignores_nested_images_and_text(tmp_path, monkeypatch):
    frames, rows, info, path = _fixture(tmp_path)
    for row in rows:
        row["stats/observation.images.front/mean"] = [[[0.1, 0.2, 0.3]]]
        row["stats/action/other"] = ["unrelated" * 1024]
        row["tasks"] = ["private task"]
    _write(path, rows)
    seen = []
    original = pq.ParquetFile.iter_batches

    def projected(self, *, columns, **options):
        seen.append(columns)
        assert set(columns) == lerobot_layout._FIELDS | {
            f"stats/action/{k}" for k in ("mean", "std", "min", "max", "count")
        }
        yield from original(self, columns=columns, **options)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", projected)
    layout = lerobot_layout.check_episode_layout(tmp_path, info, frames, None)
    assert seen and layout.status == "PASS" and layout.statistics.checked_axes == 16


@pytest.mark.parametrize(
    "reason",
    [
        "unsupported_column_type",
        "vector_width_limit",
        "expansion_limit",
        "row_limit",
        "metadata_column_limit",
        "ambiguous_column",
        "unsupported_nested_fields",
    ],
)
def test_stats_metadata_limits_run_before_batch_read(tmp_path, monkeypatch, reason):
    frames, rows, info, path = _fixture(tmp_path)
    if reason == "unsupported_column_type":
        for row in rows:
            row["stats/action/mean"] = [[1.0], [2.0]]
    elif reason == "vector_width_limit":
        # Repeated dictionary values compress to a tiny file. Never call to_pylist on them.
        rows[0]["stats/action/mean"] = [1.0] * 300_000
    elif reason == "expansion_limit":
        monkeypatch.setattr(stats, "_MAX_VALUES", 5)
    elif reason == "row_limit":
        monkeypatch.setattr(stats, "_MAX_STATS_ROWS", 1)
    elif reason == "metadata_column_limit":
        monkeypatch.setattr(stats, "_MAX_COLUMNS", 6)
    elif reason == "unsupported_nested_fields":
        for row in rows:
            row["stats"] = {"action": {"mean": [0.2]}, "other": {"label": "sensitive"}}
    else:
        for row in rows:
            row["stats/action/mean.unrelated"] = ["private note"]
    _write(path, rows)
    monkeypatch.setattr(
        pq.ParquetFile, "iter_batches", lambda *a, **kw: pytest.fail("oversize decoded")
    )
    layout = lerobot_layout.check_episode_layout(tmp_path, info, frames, None)
    assert layout.status == "INCOMPLETE"
    assert layout.issues == {"episode_statistics_" + reason: 1}
    assert str(tmp_path) not in json.dumps(layout.to_dict())


def test_no_statistics_do_not_report_a_measured_zero(tmp_path, capsys):
    _, rows, _, path = _fixture(tmp_path)
    _write(path, [{k: v for k, v in row.items() if not k.startswith("stats/")} for row in rows])
    _, _, checks = _cli(tmp_path, capsys)
    report = checks["episode_statistics"]
    assert report["status"] == "NOT_SUPPLIED" and report["moment_drift_count"] is None
    assert not report["review"]
