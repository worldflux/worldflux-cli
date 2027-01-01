"""Bounded, optional checks of per-episode LeRobot v3 vector statistics."""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass, field
import math
import struct
from typing import Any

_FEATURES = ("action", "observation.state")
_STAT_KEYS = ("count", "min", "max", "mean", "std")
_COLUMNS = {f"stats/{key}/{stat}" for key in _FEATURES for stat in _STAT_KEYS}
_MAX_COLUMNS = 4096  # physical columns in an episode metadata table
_MAX_STATS_ROWS = 250_000
_MAX_WIDTH = 1024
_MAX_VALUES = 2_000_000
_MAX_STATS_BYTES = 32 * 1024 * 1024
_MAX_FRAME_VALUES = 8_000_000
_MAX_EXAMPLES = 10
_F32 = struct.Struct("<f")


class StatsLimit(ValueError):
    """Fixed, non-sensitive reason why a metadata projection could not be checked."""


def _f32(value: float) -> float:
    return _F32.unpack(_F32.pack(value))[0]


def _moments(values: array) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))


def _sequential(values: array) -> tuple[float, float]:
    """Round each input, operation and accumulator to binary32 in frame order."""
    total = 0.0
    for x in values:
        total = _f32(total + x)
    mean = _f32(total / len(values))
    residuals = 0.0
    for x in values:
        delta = _f32(x - mean)
        residuals = _f32(residuals + _f32(delta * delta))
    return mean, _f32(math.sqrt(_f32(residuals / len(values))))


def _steps(x: float, y: float) -> float:
    # Use the coarser spacing at a power-of-two boundary, including subnormals.
    spacing = math.ldexp(1.0, max(-149, math.frexp(max(abs(x), abs(y)))[1] - 24))
    return abs(x - y) / spacing


def _rounded_pair(stored: tuple[float, float], reference: tuple[float, float]) -> bool:
    # Some converters round both moments to the same decimal precision. This
    # matters for small signals, where rounding can exceed the drift tolerance.
    return any(
        all(x == rounded or x == _f32(rounded) for x, rounded in zip(stored, pair))
        for pair in ((round(reference[0], d), round(reference[1], d)) for d in range(2, 9))
    )


def _compare_moments(
    observations: array, stored: tuple[float, float], scale: float
) -> tuple[bool, dict[str, Any] | None, list[dict[str, Any]]]:
    reference = _moments(observations)
    rounded = array("f", observations)
    input_cast = _moments(rounded)
    matched = _sequential(rounded) == stored
    candidates = []
    drift = []
    noise_floor = 64 * math.ulp(scale)
    tolerance = max(1e-5 * max(1.0, scale), 0.05 * reference[1])
    for name, actual, stable, quantized in zip(("mean", "std"), stored, reference, input_cast):
        final_cast = _f32(stable)
        error = abs(actual - stable)
        if (
            error > tolerance
            and len(observations) >= 16
            and actual not in (final_cast, _f32(quantized))
        ):
            drift.append(
                {
                    "stat": name,
                    "stored": actual,
                    "reference": stable,
                    "absolute_error": error,
                    "tolerance": tolerance,
                }
            )
        # Quantizing inputs or just the stored aggregate is ordinary practice.
        # Demand at least two float32 steps away from both explanations.
        if matched:
            steps = min(_steps(actual, final_cast), _steps(actual, _f32(quantized)))
            if steps >= 2 and error > noise_floor:
                candidates.append(
                    {
                        "stat": name,
                        "stored": actual,
                        "reference": stable,
                        "reference_cast_float32": final_cast,
                        "absolute_error": error,
                        "minimum_float32_steps": steps,
                    }
                )
    if drift and (_rounded_pair(stored, reference) or _rounded_pair(stored, input_cast)):
        drift = []
    witness = max(candidates, key=lambda item: item["minimum_float32_steps"], default=None)
    return matched, witness, drift


def _vector(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _finite(x: Any) -> bool:
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


@dataclass
class EpisodeStatistics:
    """Retain only bounded evidence, never a copy of the statistics table."""

    rows: int = 0
    values: int = 0
    decoded_bytes: int = 0
    frame_values: int = 0
    checked_axes: int = 0
    constant_axes: int = 0
    matching_axes: int = 0
    distinctive_axes: int = 0
    distinctive_episodes: int = 0
    max_absolute_error: float = 0.0
    max_steps: float = 0.0
    drift_count: int = 0
    drift_examples: list[dict[str, Any]] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    examples: list[dict[str, Any]] = field(default_factory=list)

    def projection(self, table: Any) -> list[str]:
        """Check types and physical expansion *before* decoding any list values."""
        import pyarrow.types as types

        if table.metadata.num_columns > _MAX_COLUMNS:
            raise StatsLimit("metadata_column_limit")
        schema = table.schema_arrow
        counts = Counter(schema.names)
        # A nested struct is a different serialization from the flat names
        # used in v3. Selecting its parent could also load unrelated features.
        if counts["stats"] == 1:
            parent = schema.field("stats").type
            if types.is_struct(parent) and any(field.name in _FEATURES for field in parent):
                raise StatsLimit("unsupported_nested_fields")
        if any(f"stats/{feature}" in counts for feature in _FEATURES):
            raise StatsLimit("unsupported_nested_fields")
        keys = sorted(_COLUMNS.intersection(counts))
        if not keys:
            return []
        self.rows += table.metadata.num_rows
        if self.rows > _MAX_STATS_ROWS:
            raise StatsLimit("row_limit")

        # A logical list field has a physical suffix such as ".list.element".
        # Do not split on dots: observation.state is itself part of a field name.
        paths = [table.schema.column(i).path for i in range(table.metadata.num_columns)]
        for key in keys:
            leaves = [
                i for i, path in enumerate(paths) if path == key or path.startswith(key + ".")
            ]
            if counts[key] != 1 or len(leaves) != 1:
                raise StatsLimit("ambiguous_column")
            dtype = schema.field(key).type
            width = 1 if key.endswith("/count") else _MAX_WIDTH
            fixed = 1
            if types.is_fixed_size_list(dtype):
                fixed = dtype.list_size
                if not 1 <= fixed <= width:
                    raise StatsLimit("vector_width_limit")
                dtype = dtype.value_type
            elif types.is_list(dtype) or types.is_large_list(dtype):
                dtype = dtype.value_type
            if not (types.is_floating(dtype) or types.is_integer(dtype)):
                raise StatsLimit("unsupported_column_type")
            for i in range(table.metadata.num_row_groups):
                group = table.metadata.row_group(i)
                column = group.column(leaves[0])
                # A compact dictionary or run of null lists can expand greatly.
                n = max(column.num_values, fixed * group.num_rows)
                if n > group.num_rows * width:
                    raise StatsLimit("vector_width_limit")
                self.values += n
                self.decoded_bytes += max(n * 8, column.total_uncompressed_size)
                if self.values > _MAX_VALUES or self.decoded_bytes > _MAX_STATS_BYTES:
                    raise StatsLimit("expansion_limit")
        return keys

    @staticmethod
    def read_row(batch: Any, keys: list[str], row: int) -> dict[str, Any]:
        record = {}
        for key in keys:
            item = batch.column(key)[row]
            if item.is_valid and hasattr(item, "values") and len(item.values) > _MAX_WIDTH:
                raise StatsLimit("vector_width_limit")
            record[key] = item.as_py()
        return record

    def observe(
        self,
        statistics: dict[str, Any],
        frames: list[dict[str, Any]],
        bounds: tuple[int, int],
        metadata_row: int,
        table: int,
    ) -> None:
        """Compare complete episodes only, without sorting or filling gaps."""
        start, end = bounds
        count = end - start
        episode = frames[start]["episode_index"]
        if any(
            frames[i]["episode_index"] != episode
            or type(frames[i].get("frame_index")) is not int
            or frames[i]["frame_index"] != i - start
            for i in range(start, end)
        ):
            self.skipped["unconfirmed_frame_order"] += 1
            return
        previous = self.distinctive_axes
        for key in _FEATURES:
            prefix = f"stats/{key}/"
            fields = {name: _vector(statistics.get(prefix + name)) for name in _STAT_KEYS}
            if not any(prefix + name in statistics for name in _STAT_KEYS):
                continue
            if any(not val or not all(map(_finite, val)) for val in fields.values()):
                self.skipped["incomplete_statistics"] += 1
                continue
            if fields["count"] != [count]:
                self.skipped["count_mismatch"] += 1
                continue
            width = len(fields["mean"])
            if any(len(fields[name]) != width for name in _STAT_KEYS if name != "count"):
                self.skipped["statistics_shape_mismatch"] += 1
                continue
            self.frame_values += count * width
            if self.frame_values > _MAX_FRAME_VALUES:
                raise StatsLimit("frame_value_limit")
            if any(
                not isinstance(v := frames[i].get(key), list)
                or len(v) != width
                or not all(map(_finite, v))
                for i in range(start, end)
            ):
                self.skipped["missing_or_invalid_frames"] += 1
                continue
            evidence: list[dict[str, Any]] = []
            location = {
                "episode_index": episode,
                "metadata_table": table,
                "metadata_row": metadata_row,
                "field": key,
                "sample_count": count,
            }
            eligible = matched = 0
            try:
                for dim in range(width):
                    values = array("d", (frames[i][key][dim] for i in range(start, end)))
                    lo, hi = min(values), max(values)
                    if fields["min"][dim] not in (lo, _f32(lo)) or fields["max"][dim] not in (
                        hi,
                        _f32(hi),
                    ):
                        self.skipped["extrema_mismatch"] += 1
                        break
                    stored = fields["mean"][dim], fields["std"][dim]
                    if stored[1] < 0:
                        self.skipped["invalid_std"] += 1
                        break
                    if _f32(lo) == _f32(hi):
                        self.constant_axes += 1
                        continue
                    eligible += 1
                    consistent, witness, drift = _compare_moments(
                        values, stored, max(abs(lo), abs(hi))
                    )
                    matched += int(consistent)
                    if witness:
                        evidence.append({"dim": dim, **witness})
                    for item in drift:
                        self.drift_count += 1
                        if len(self.drift_examples) < _MAX_EXAMPLES:
                            self.drift_examples.append({**location, "dim": dim, **item})
            except (ValueError, OverflowError, struct.error):
                self.skipped["outside_float32_range"] += 1
                continue
            self.checked_axes += eligible
            self.matching_axes += matched
            if eligible != matched or count < 16:
                continue
            # Require agreement on the entire nonconstant vector, not isolated values.
            for example in evidence:
                self.distinctive_axes += 1
                self.max_absolute_error = max(self.max_absolute_error, example["absolute_error"])
                self.max_steps = max(self.max_steps, example["minimum_float32_steps"])
                if len(self.examples) < _MAX_EXAMPLES:
                    self.examples.append({**location, **example})
        self.distinctive_episodes += int(self.distinctive_axes > previous)

    def summary(self, layout_status: str) -> dict[str, Any]:
        if layout_status in ("FAIL", "INCOMPLETE"):
            status = "NOT_CHECKED"
        elif not self.rows:
            status = "NOT_SUPPLIED"
        elif self.skipped:
            status = "NOT_COMPARABLE"
        else:
            status = "CHECKED"
        usable = status == "CHECKED"
        precision_loss = usable and self.distinctive_axes >= 4 and self.distinctive_episodes >= 2
        return {
            "status": status,
            "metadata_rows": self.rows,
            "checked_axes": self.checked_axes,
            "constant_axes": self.constant_axes,
            "matching_axes": self.matching_axes,
            "distinctive_axes": self.distinctive_axes,
            "distinctive_episodes": self.distinctive_episodes,
            "skipped": dict(self.skipped),
            "float32_provenance": precision_loss,
            "moment_drift_count": self.drift_count if usable else None,
            "review": precision_loss or bool(usable and self.drift_count),
        }
