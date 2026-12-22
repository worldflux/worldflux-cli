"""Cross-check LeRobot v3 episode and camera references against local shards.

An episode is not a file. Use the metadata joins described in
https://huggingface.co/docs/lerobot/lerobot-dataset-v3, including when multiple
episodes share an MP4. No media decoders are needed for this metadata check.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterator

from .lerobot_episode_stats import EpisodeStatistics, StatsLimit

_MAX_META_ROWS = 250_000
_MAX_META_BYTES = 64 * 1024 * 1024
_MAX_VIDEO_REFERENCES = 250_000
_DATA_DEFAULT = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_VIDEO_DEFAULT = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
_TOKEN = re.compile(r"\{(chunk_index|file_index)(?::0?([1-9])d)?\}")
_FIELDS = {
    "episode_index",
    "length",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
}


@dataclass
class EpisodeLayout:
    status: str = "NOT_APPLICABLE"
    tables: int = 0
    episodes: int = 0
    issues: Counter[str] = field(default_factory=Counter)
    examples: list[dict[str, Any]] = field(default_factory=list)
    videos: dict[Path, list[tuple[int, float, float]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    fingerprint: str = ""
    data_shards_checked: bool = False
    statistics: EpisodeStatistics = field(default_factory=EpisodeStatistics)

    def issue(self, kind: str, **where: Any) -> None:
        self.issues[kind] += 1
        if len(self.examples) < 12:
            self.examples.append({"kind": kind, **where})

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tables": self.tables,
            "data_shards_checked": self.data_shards_checked,
            "episodes": self.episodes,
            "video_shards": len(self.videos),
            "issues": dict(self.issues),
            "examples": self.examples,
            "metadata_sha256": self.fingerprint,
        }


def _index(value: Any) -> bool:
    return type(value) is int and 0 <= value < 1 << 63


def _shard(template: Any, chunk: int, file: int, camera: str = "") -> str:
    """Render only the numeric and camera fields in a v3 path template."""
    if not isinstance(template, str) or len(template) > 1024:
        raise ValueError("Unsupported shard template")
    if not re.fullmatch(r"[A-Za-z0-9_.-]*", camera) or camera in {".", ".."}:
        raise ValueError("Unsupported camera key")

    def replace(match: re.Match[str]) -> str:
        number = chunk if match.group(1) == "chunk_index" else file
        return str(number).zfill(int(match.group(2) or 0))

    path = _TOKEN.sub(replace, template.replace("{video_key}", camera)).replace("\\", "/")
    parts = PurePosixPath(path)
    if (
        parts.is_absolute()
        or ".." in parts.parts
        or any(c in path for c in (":", "{", "}", "\x00"))
    ):
        raise ValueError("Unsupported or nonlocal shard path")
    return parts.as_posix()


def _local(root: Path, path: Path, follow: bool) -> Path:
    resolved = path.resolve()
    if not follow and not resolved.is_relative_to(root):
        raise ValueError("External metadata or video link")
    return resolved


@dataclass
class _FrameIndex:
    files: dict[int, set[str]] = field(default_factory=lambda: defaultdict(set))
    lengths: Counter[int] = field(default_factory=Counter)
    bounds: dict[int, tuple[int, int]] = field(default_factory=dict)


def _index_frames(
    layout: EpisodeLayout, frames: list[dict[str, Any]], sources: list[dict[str, Any]]
) -> _FrameIndex:
    index = _FrameIndex()
    row = 0
    for source in sources:
        name = source["file"]
        if source.get("rows_without_episode_index"):
            layout.issue(
                "missing_episode_index", file=name, rows=source["rows_without_episode_index"]
            )
        for local in range(source["loaded_rows"]):
            frame = frames[row]
            episode = frame.get("episode_index")
            if not _index(episode):
                layout.issue("invalid_episode_index", file=name, row=local)
            else:
                index.lengths[episode] += 1
                index.files[episode].add(name)
                first, _ = index.bounds.get(episode, (row, row))
                index.bounds[episode] = (first, row + 1)
                if "index" in frame and (not _index(frame["index"]) or frame["index"] != row):
                    layout.issue(
                        "global_index_mismatch",
                        file=name,
                        row=local,
                        episode_index=episode,
                        expected=row,
                    )
            row += 1
    return index


def _episode_rows(
    root: Path, layout: EpisodeLayout, cameras: list[str], follow: bool
) -> Iterator[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    import pyarrow.parquet as pq
    import pyarrow.types as pq_types

    directory = _local(root, root / "meta" / "episodes", follow)
    paths = sorted(directory.glob("chunk-*/file-*.parquet"))
    if not paths:
        raise ValueError("Missing meta/episodes/chunk-*/file-*.parquet")
    columns = _FIELDS | {
        f"videos/{camera}/{key}"
        for camera in cameras
        for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    }
    digest = hashlib.sha256()
    byte_count = 0
    for path in paths:
        relative = "meta/episodes/" + path.relative_to(directory).as_posix()
        with pq.ParquetFile(
            _local(root, path, follow),
            thrift_string_size_limit=8 * 1024 * 1024,
            thrift_container_size_limit=250_000,
        ) as table:
            layout.tables += 1
            rows = layout.episodes + table.metadata.num_rows
            if rows > _MAX_META_ROWS or rows * len(cameras) > _MAX_VIDEO_REFERENCES:
                raise ValueError(f"Episode or video reference limit reached in {relative}")
            statistics = layout.statistics.projection(table)
            selected = sorted(columns.intersection(table.schema_arrow.names))
            if "episode_index" not in selected:
                raise ValueError(f"Missing episode_index in {relative}")
            # Reference columns are scalar. Statistics have a separate list
            # expansion budget and must not enter a generic to_pylist call.
            for key in selected:
                typ = table.schema_arrow.field(key).type
                if not (
                    pq_types.is_integer(typ) or pq_types.is_floating(typ) or pq_types.is_null(typ)
                ):
                    raise ValueError(f"Expected numeric metadata field {key} in {relative}")
            for i in range(table.metadata.num_row_groups):
                group = table.metadata.row_group(i)
                for j in range(group.num_columns):
                    col = group.column(j)
                    if col.path_in_schema in selected:
                        byte_count += col.total_uncompressed_size
            if byte_count > _MAX_META_BYTES:
                raise ValueError(f"Metadata column budget exceeded at {relative}")
            row = 0
            for batch in table.iter_batches(
                columns=selected + statistics, batch_size=128 if statistics else 1024, use_threads=False
            ):
                for local, record in enumerate(batch.select(selected).to_pylist()):
                    digest.update(
                        json.dumps(
                            record, separators=(",", ":"), sort_keys=True, allow_nan=False
                        ).encode()
                    )
                    digest.update(b"\n")
                    layout.episodes += 1
                    moments = layout.statistics.read_row(batch, statistics, local)
                    yield record, {"metadata": relative, "row": row}, moments
                    row += 1
    if layout.statistics.rows and layout.statistics.rows != layout.episodes:
        layout.statistics.skipped["incomplete_statistics_shards"] += 1
    layout.fingerprint = digest.hexdigest()


def _check_data(
    layout: EpisodeLayout,
    index: _FrameIndex,
    episode: int,
    row: dict[str, Any],
    location: dict[str, Any],
    info: dict[str, Any],
) -> None:
    count = index.lengths[episode]
    if not _index(row.get("length")) or row["length"] != count:
        layout.issue(
            "episode_length_mismatch",
            **location,
            field="length",
            observed=count,
            declared=row.get("length"),
        )
    if "dataset_from_index" in row or "dataset_to_index" in row:
        declared = (row.get("dataset_from_index"), row.get("dataset_to_index"))
        if (
            not all(map(_index, declared))
            or declared != index.bounds[episode]
            or declared[1] - declared[0] != count
        ):
            layout.issue(
                "episode_range_mismatch",
                **location,
                observed=index.bounds[episode],
                declared=declared,
            )
    chunk, shard = row.get("data/chunk_index"), row.get("data/file_index")
    if not _index(chunk) or not _index(shard):
        layout.issue("invalid_data_pointer", **location)
    elif layout.data_shards_checked:
        filename = _shard(info.get("data_path", _DATA_DEFAULT), chunk, shard)
        if filename not in index.files[episode]:
            layout.issue(
                "data_pointer_mismatch",
                **location,
                field="data/file_index",
                declared=filename,
                observed=sorted(index.files[episode])[:3],
            )


def _check_video(
    layout: EpisodeLayout,
    row: dict[str, Any],
    location: dict[str, Any],
    root: Path,
    template: str,
    camera: str,
    follow: bool,
    cache: dict[str, Path | None],
) -> None:
    prefix = f"videos/{camera}/"
    chunk, shard = row.get(prefix + "chunk_index"), row.get(prefix + "file_index")
    start, stop = row.get(prefix + "from_timestamp"), row.get(prefix + "to_timestamp")
    if not _index(chunk) or not _index(shard):
        layout.issue("invalid_video_pointer", **location, camera=camera)
        return
    if start is None or stop is None or not 0 <= start < stop:
        layout.issue("invalid_video_interval", **location, camera=camera)
        return
    filename = _shard(template, chunk, shard, camera)
    if filename not in cache:
        video = _local(root, root / filename, follow)
        cache[filename] = video if video.is_file() else None
    path = cache[filename]
    if path is None:
        layout.issue("missing_video_shard", **location, camera=camera, declared=filename)
        return
    layout.videos[path].append((row["episode_index"], float(start), float(stop)))


def check_episode_layout(
    root: Path | None,
    info: dict[str, Any] | None,
    frames: list[dict[str, Any]],
    coverage: dict[str, Any] | None,
    *,
    follow_symlinks: bool = False,
) -> EpisodeLayout:
    """Compare the declared v3 layout with all decoded rows and any known source paths."""
    layout = EpisodeLayout()
    if (
        root is None
        or not info
        or not str(info.get("codebase_version", "")).lower().startswith(("v3.", "3."))
    ):
        return layout
    layout.status = "INCOMPLETE"
    if coverage is not None and coverage["status"] != "complete":
        # Comparing a loaded prefix to whole-dataset counts fabricates mismatches.
        layout.issue("partial_frame_coverage")
        return layout

    root = root.resolve()
    layout.data_shards_checked = coverage is not None
    sources = (
        coverage["files"] if coverage is not None else [{"file": "", "loaded_rows": len(frames)}]
    )
    index = _index_frames(layout, frames, sources)
    try:
        features = info.get("features") or {}
        cameras = sorted(
            k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") == "video"
        )
        seen: set[int] = set()
        video_files: dict[str, Path | None] = {}
        for record, location, moments in _episode_rows(root, layout, cameras, follow_symlinks):
            episode = record["episode_index"]
            if not _index(episode):
                layout.issue("invalid_metadata_episode", **location)
                continue
            location["episode_index"] = episode
            if episode in seen:
                layout.issue("duplicate_episode_metadata", **location)
                continue
            seen.add(episode)
            if episode not in index.lengths:
                layout.issue("episode_data_missing", **location)
                continue
            _check_data(layout, index, episode, record, location, info)
            if moments and not layout.issues:
                start, stop = index.bounds[episode]
                if stop - start != index.lengths[episode]:
                    layout.statistics.skipped["interleaved_episode"] += 1
                else:
                    layout.statistics.observe(moments, frames, (start, stop), location["row"], layout.tables - 1)
            for camera in cameras:
                _check_video(
                    layout,
                    record,
                    location,
                    root,
                    info.get("video_path", _VIDEO_DEFAULT),
                    camera,
                    follow_symlinks,
                    video_files,
                )
        for episode in sorted(index.lengths.keys() - seen):
            layout.issue("missing_episode_row", episode_index=episode)
        for key, count in (("total_episodes", len(index.lengths)), ("total_frames", len(frames))):
            if key in info and (not _index(info[key]) or info[key] != count):
                layout.issue(
                    "dataset_count_mismatch", field=key, observed=count, declared=info[key]
                )
        for video, spans in layout.videos.items():
            spans.sort(key=lambda s: s[1])
            for prev, cur in zip(spans, spans[1:]):
                if cur[1] + 1e-6 < prev[2]:
                    layout.issue(
                        "overlapping_video_intervals",
                        file=video.name,
                        episode_index=cur[0],
                        prior_episode=prev[0],
                    )
        layout.status = "FAIL" if layout.issues else "PASS"
    except StatsLimit as exc:
        layout.statistics.skipped[str(exc)] += 1
        layout.issue("episode_statistics_" + str(exc), metadata_table=layout.tables - 1)
    except ImportError:
        layout.issue("metadata_requires_pyarrow")
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError, AttributeError, KeyError):
        # Arrow error text can contain arbitrary metadata values and physical paths.
        layout.issue("episode_metadata_unreadable")
    return layout
