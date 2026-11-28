from __future__ import annotations

import numpy as np
import pytest

from svs.embeddings import l2_normalize
from svs.evaluate import (
    MISS,
    dedupe_videos,
    exact_ranker,
    load_queries,
    metrics_from_ranks,
    rank_of,
)
from svs.schemas import make_video_id


def test_metrics_by_hand():
    m = metrics_from_ranks([1, 2, 6, MISS])
    assert (m.r1, m.r5, m.r10) == (25.0, 50.0, 75.0)
    assert m.medr == pytest.approx((2 + 6) / 2)
    assert m.mrr == pytest.approx((1 + 1 / 2 + 1 / 6 + 0) / 4)


def test_rank_of_and_dedupe():
    ranked = dedupe_videos(["b", "b", "a", "c", "a"])  # segments of b scored highest
    assert ranked == ["b", "a", "c"]
    assert (rank_of("a", ranked), rank_of("z", ranked)) == (2, MISS)


def test_load_queries_uses_test_split_only():
    captions = {
        "video1": {"split": "train", "category": 0, "captions": ["x", "y"]},
        "video7010": {"split": "test", "category": 0, "captions": ["a dog", "a puppy", "a pet"]},
    }
    q = load_queries(captions, per_video=2)
    assert q == [
        ("a dog", make_video_id("video7010.mp4")),
        ("a puppy", make_video_id("video7010.mp4")),
    ]


def test_exact_ranker_uses_best_segment_and_gallery():
    # video "a": two segments, one matches the query; "b" matches a bit less; "c" outside gallery
    vecs = l2_normalize(
        np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [1, 0, 0]], dtype=np.float32)
    )
    payloads = [{"video_id": v} for v in ["a", "a", "b", "c"]]
    rank = exact_ranker(payloads, vecs, gallery={"a", "b"})
    [ranked] = rank(l2_normalize(np.array([[1, 0, 0]], dtype=np.float32)))
    assert ranked == ["a", "b"]  # "c" scores as high as "a" but isn't in the gallery
