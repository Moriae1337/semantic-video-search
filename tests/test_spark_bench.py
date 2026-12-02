"""Pure helpers of the C4 / B4 benchmarks (no Spark session, no Qdrant, no model)."""

import numpy as np
import pytest

pytest.importorskip("pyspark")

from svs.spark.bench import evaluate_vectors, percentiles  # noqa: E402


def test_percentiles_in_ms():
    p = percentiles([0.001] * 19 + [0.1])
    assert p["p50_ms"] == pytest.approx(1.0)
    assert p["p95_ms"] == pytest.approx(5.95)  # numpy linear interpolation
    assert p["mean_ms"] == pytest.approx(5.95)


def test_evaluate_vectors_ranks_videos_not_segments():
    # three videos, video "a" has two segments; queries point straight at their targets
    vids = ["a", "a", "b", "c"]
    vecs = np.eye(4, dtype=np.float32)
    queries = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0.9, 0, 0, 0.1]], dtype=np.float32)
    m = evaluate_vectors(vids, vecs, queries, ["a", "b", "c"])
    # "a" and "b" rank first; "c" is second behind "a" (segments of one video count once)
    assert m.queries == 3
    assert m.r1 == pytest.approx(200 / 3)
    assert m.r5 == pytest.approx(100.0)
