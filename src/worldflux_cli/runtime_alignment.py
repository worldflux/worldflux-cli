"""One-to-one, order-preserving RT05 sample alignment in integer clock units."""
from __future__ import annotations

from bisect import bisect_left


def _nearest(keys: list[tuple[int, int]], target: int, lo: int, hi: int) -> int:
    """Closest key in [lo, hi), preferring the earlier key then source row."""
    if hi == lo + 1:
        return lo
    pos = bisect_left(keys, (target,), lo, hi)
    if pos == lo:
        return pos
    before = keys[pos - 1][0]
    if pos == hi or target - before <= keys[pos][0] - target:
        return bisect_left(keys, (before,), lo, pos)
    return pos


def ordered_pairs(
    whole: list[tuple[int, int]],
    subsystem: list[tuple[int, int]],
    tolerance: int = 0,
) -> list[tuple[int, int, int]]:
    """Return original row pairs and absolute skew, with each sample used at most once.

    Maximize the number of pairs within the inclusive tolerance, preserving
    (clock, source row) order. Among those solutions prefer lower skew from
    the latest matched pair backwards, then the earlier whole and subsystem
    positions. This priority is deterministic even for duplicate timestamps.
    It does not minimize the sum of all skews.

    Matching the earliest feasible pair leaves the longest possible suffix
    for both inputs. After this linear sweep each pair gives lower bounds
    on the positions of that match in *any* maximum-cardinality solution.
    Fix the suffix in reverse order. An alternative for the current pair
    must keep at least one position at its lower bound, otherwise inserting
    the original pair immediately before it would increase cardinality.
    Two binary searches therefore suffice per pair, even at high sample rates.
    """
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("Alignment tolerance must be a nonnegative integer.")
    for samples in (whole, subsystem):
        if any(type(clock) is not int or type(row) is not int for clock, row in samples):
            raise ValueError("Alignment clocks and row indices must be integers.")
    left, right = sorted(whole), sorted(subsystem)
    i = j = 0
    earliest: list[tuple[int, int]] = []
    while i < len(left) and j < len(right):
        delta = left[i][0] - right[j][0]
        if delta < -tolerance:
            i += 1
        elif delta > tolerance:
            j += 1
        else:
            earliest.append((i, j))
            i += 1
            j += 1

    end_i, end_j = len(left), len(right)
    result = []
    for i, j in reversed(earliest):
        if left[i][0] < right[j][0]:
            i = _nearest(left, right[j][0], i, end_i)
        elif right[j][0] < left[i][0]:
            j = _nearest(right, left[i][0], j, end_j)
        result.append((left[i][1], right[j][1], abs(left[i][0] - right[j][0])))
        end_i, end_j = i, j
    result.reverse()
    return result
