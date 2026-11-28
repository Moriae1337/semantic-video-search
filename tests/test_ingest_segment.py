from __future__ import annotations

import math

import pytest

from svs.ingest.segment import frame_times_for, plan_segments
from svs.schemas import Segment, make_segment_id


def _bounds(plans):
    return [(p.start, p.end) for p in plans]


def test_example_from_docs():
    plans = plan_segments(12.0, segment_seconds=5.0, frames_per_segment=4)
    assert _bounds(plans) == [(0.0, 5.0), (5.0, 12.0)]  # 2 s tail merged into segment 1
    assert plans[0].frame_times == (0.625, 1.875, 3.125, 4.375)
    assert plans[1].frame_times == (5.875, 7.625, 9.375, 11.125)


def test_exact_multiple_has_no_tail():
    assert _bounds(plan_segments(10.0, 5.0, 4)) == [(0.0, 5.0), (5.0, 10.0)]


def test_long_tail_becomes_own_segment():
    assert _bounds(plan_segments(13.0, 5.0, 4)) == [(0.0, 5.0), (5.0, 10.0), (10.0, 13.0)]


def test_tail_threshold_is_configurable():
    assert len(plan_segments(12.0, 5.0, 4, min_tail_seconds=1.0)) == 3


def test_video_shorter_than_one_segment():
    plans = plan_segments(2.0, 5.0, 4)
    assert _bounds(plans) == [(0.0, 2.0)]
    assert plans[0].frame_times == (0.25, 0.75, 1.25, 1.75)


@pytest.mark.parametrize("duration", [0.0, -1.0, 1e-6, math.nan, math.inf])
def test_zero_or_broken_duration_gives_no_segments(duration):
    assert plan_segments(duration, 5.0, 4) == []


def test_float_noise_does_not_create_tiny_segment():
    plans = plan_segments(15.000000001, 5.0, 4)
    assert _bounds(plans) == [(0.0, 5.0), (5.0, 10.0), (10.0, 15.0)]


def test_single_frame_is_in_the_middle():
    assert frame_times_for(0.0, 5.0, 1) == (2.5,)


@pytest.mark.parametrize("kwargs", [{"segment_seconds": 0}, {"frames_per_segment": 0}])
def test_invalid_params(kwargs):
    params = {"segment_seconds": 5.0, "frames_per_segment": 4} | kwargs
    with pytest.raises(ValueError):
        plan_segments(10.0, **params)


@pytest.mark.parametrize("duration", [0.001, 0.3, 4.99, 5.0, 7.5, 61.37, 3600.0])
def test_plans_satisfy_the_contract(duration):
    """Every plan must become a valid `Segment`: contiguous, covers the video, frames inside."""
    plans = plan_segments(duration, 5.0, 4)
    assert plans[0].start == 0.0
    assert plans[-1].end == pytest.approx(duration, abs=1e-6)
    for prev, cur in zip(plans, plans[1:], strict=False):
        assert prev.end == cur.start
    for p in plans:
        Segment(
            segment_id=make_segment_id("v", p.index),
            video_id="v",
            index=p.index,
            start=p.start,
            end=p.end,
            frame_paths=[f"f{i}.jpg" for i in range(len(p.frame_times))],
            frame_times=list(p.frame_times),
            thumbnail_path="thumb.jpg",
        )
