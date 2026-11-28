"""Segment planning: video duration -> segment boundaries and frame timestamps.

Pure math, no video decoding and no disk access. Planning is cheap and deterministic, so the
expensive part (decoding frames) can be split across workers and re-runs give the same segments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Videos shorter than this produce no segments (avoids zero-length ranges after rounding).
MIN_DURATION = 1e-3
_DECIMALS = 6


@dataclass(frozen=True)
class SegmentPlan:
    """Where one segment starts and ends and which moments to grab frames from."""

    index: int
    start: float
    end: float
    frame_times: tuple[float, ...]


def frame_times_for(start: float, end: float, n: int) -> tuple[float, ...]:
    """`n` timestamps spread evenly over [start, end], each in the centre of its sub-interval.

    Centres instead of edges: a frame never lands exactly on a segment boundary, where a scene
    cut or a black transition frame is most likely.
    """
    step = (end - start) / n
    times = (round(start + (i + 0.5) * step, _DECIMALS) for i in range(n))
    return tuple(min(max(t, start), end) for t in times)


def plan_segments(
    duration: float,
    segment_seconds: float,
    frames_per_segment: int,
    min_tail_seconds: float | None = None,
) -> list[SegmentPlan]:
    """Cut [0, duration] into fixed-length segments.

    - A tail shorter than `min_tail_seconds` (default: half a segment) is merged into the
      previous segment, so there are no tiny segments with near-duplicate frames.
    - A video shorter than one segment gives a single segment [0, duration].
    - A video with (near) zero duration gives no segments.
    """
    if segment_seconds <= 0:
        raise ValueError(f"segment_seconds must be > 0, got {segment_seconds}")
    if frames_per_segment < 1:
        raise ValueError(f"frames_per_segment must be >= 1, got {frames_per_segment}")
    if not math.isfinite(duration) or duration < MIN_DURATION:
        return []
    if min_tail_seconds is None:
        min_tail_seconds = segment_seconds / 2

    n_full = int(duration // segment_seconds)
    bounds = [(i * segment_seconds, (i + 1) * segment_seconds) for i in range(n_full)]

    tail = duration - n_full * segment_seconds
    if tail > 0:
        if bounds and tail < min_tail_seconds:
            bounds[-1] = (bounds[-1][0], duration)  # merge the short tail into the last segment
        else:
            bounds.append((n_full * segment_seconds, duration))

    plans = []
    for index, (start, end) in enumerate(bounds):
        start, end = round(start, _DECIMALS), round(end, _DECIMALS)
        times = frame_times_for(start, end, frames_per_segment)
        plans.append(SegmentPlan(index=index, start=start, end=end, frame_times=times))
    return plans
