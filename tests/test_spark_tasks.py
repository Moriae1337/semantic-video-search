"""What runs inside Spark tasks, tested as plain Python (no Spark, no Java needed)."""

from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")

from fakes import ColorEmbedder  # noqa: E402
from video_utils import make_video  # noqa: E402

from svs.config import Settings  # noqa: E402
from svs.spark import tasks  # noqa: E402
from svs.store import QdrantStore  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    s = Settings(
        data_dir=tmp_path / "data",
        segment_seconds=1.0,
        frames_per_segment=2,
        qdrant_path=tmp_path / "qdrant",
        _env_file=None,
    )
    (s.data_dir / "raw").mkdir(parents=True)
    return s


def test_process_videos_nests_segments_and_keeps_failures(settings):
    good = make_video(settings.data_dir / "raw" / "a.mp4", seconds=3)
    bad = settings.data_dir / "raw" / "broken.mp4"
    bad.write_bytes(b"not a video")

    good_rec, bad_rec = tasks.process_videos([str(good), str(bad)], settings)
    assert good_rec["ok"] and good_rec["path"] == "raw/a.mp4" and not good_rec["reused"]
    assert [s["index"] for s in good_rec["segments"]] == [0, 1, 2]
    assert good_rec["segments"][1]["start"] == 1.0
    assert bad_rec["ok"] is False and bad_rec["error"] and bad_rec["segments"] == []

    [again] = tasks.process_videos([f"file://{good.resolve().as_posix()}"], settings)
    assert again["reused"]  # the manifest is there: no second decode


def _segment_rows(settings) -> list[dict]:
    video = make_video(settings.data_dir / "raw" / "a.mp4", seconds=3)
    [rec] = tasks.process_videos([str(video)], settings)
    return [{**s, "video_id": rec["video_id"]} for s in rec["segments"]]


def test_embed_segments_gives_one_normalized_point_per_segment(settings):
    rows = _segment_rows(settings)
    points = list(tasks.embed_segments(rows, settings, batch=2, embedder=ColorEmbedder()))
    assert [p["segment_id"] for p in points] == [r["segment_id"] for r in rows]
    assert all(abs(np.linalg.norm(p["vector"]) - 1) < 1e-5 for p in points)
    assert points[0]["model"] == "fake/color" and points[0]["frame_index"] is None


def test_upsert_partition_writes_searchable_points(settings):
    points = list(tasks.embed_segments(_segment_rows(settings), settings, embedder=ColorEmbedder()))
    setup = QdrantStore.from_settings(settings)
    setup.ensure_collection(3)
    setup.close()  # local mode: one client at a time holds the folder
    assert list(tasks.upsert_partition(iter(points), settings, batch=2)) == [3]
    store = QdrantStore.from_settings(settings)
    try:
        [hit] = store.search(np.array([0, 1, 0], np.float32), 1)  # the green second
        assert hit.payload["start"] == 1.0 and hit.payload["clip_path"] is None
    finally:
        store.close()


def test_map_reduce_topk_equals_brute_force():
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(1000, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = vecs[:5] + 0.01
    rows = [{"point_id": str(i), "vector": v.tolist()} for i, v in enumerate(vecs)]

    # three "partitions", small blocks: the merge across blocks and partitions is exercised
    partial: dict[int, list] = {}
    for part in (rows[:300], rows[300:700], rows[700:]):
        for q, hits in tasks.local_topk(part, queries, k=7, block=64):
            partial[q] = tasks.merge_topk(partial.get(q, []), hits, 7)

    truth = np.argsort(-(vecs @ queries.T), axis=0)[:7].T
    for q in range(5):
        assert [pid for _, pid in partial[q]] == [str(i) for i in truth[q]]


def test_recall_at_k():
    assert tasks.recall_at_k(["a", "b", "c", "d"], ["a", "x", "c", "y"]) == 0.5
    assert tasks.recall_at_k([], []) == 1.0


def test_noisy_copies_are_valid_points():
    row = {"point_id": str(uuid.uuid4()), "vector": [1.0, 0.0, 0.0, 0.0]}
    out = list(tasks.noisy_copies([row], copies=3))
    assert len(out) == 4 and out[0] is row
    ids = [r["point_id"] for r in out[1:]]
    assert len(set(ids)) == 3 and all(uuid.UUID(i) for i in ids)
    assert ids == [r["point_id"] for r in list(tasks.noisy_copies([row], copies=3))[1:]]
    for r in out[1:]:
        v = np.asarray(r["vector"])
        assert abs(np.linalg.norm(v) - 1) < 1e-5 and v[0] > 0.99  # close to the original


def test_amdahl_fit_recovers_the_parallel_fraction():
    path = Path(__file__).parents[1] / "scripts" / "bench_spark.py"
    spec = importlib.util.spec_from_file_location("bench_spark", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)  # type: ignore[union-attr]
    cores = [1, 2, 4, 8, 16]
    speedups = [1 / ((1 - 0.9) + 0.9 / n) for n in cores]
    assert bench.amdahl_fraction(cores, speedups) == pytest.approx(0.9, abs=1e-6)
