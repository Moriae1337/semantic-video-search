"""The Spark jobs on a real local Spark (local[2]). Skipped without pyspark + Java, and on
native Windows, where Spark's file I/O needs Hadoop's winutils (run them in WSL)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("pyspark")
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    pytest.skip("no Java for Spark", allow_module_level=True)
if os.name == "nt":
    pytest.skip("Spark file I/O needs winutils on Windows: run in WSL", allow_module_level=True)

from fakes import ColorEmbedder  # noqa: E402
from video_utils import make_video  # noqa: E402

from svs.config import Settings  # noqa: E402
from svs.spark import jobs  # noqa: E402
from svs.store import QdrantStore  # noqa: E402

TESTS = str(Path(__file__).parent)


@pytest.fixture(scope="module")
def spark():
    from svs.spark.session import make_spark

    # Spark's Python workers are new processes: they must find `fakes` too
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [TESTS, os.environ.get("PYTHONPATH")]))
    session = make_spark("local[2]", "svs-tests", "1g", {"spark.sql.shuffle.partitions": "4"})
    yield session
    session.stop()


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


def _videos(settings, n=3) -> list[str]:
    paths = [make_video(settings.data_dir / "raw" / f"v{i}.mp4", seconds=3) for i in range(n)]
    broken = settings.data_dir / "raw" / "broken.mp4"
    broken.write_bytes(b"not a video")
    return [str(p) for p in [*paths, broken]]


def test_pipeline_end_to_end(spark, settings):
    report = jobs.run_pipeline(
        spark, _videos(settings), settings, embed_partitions=2, make_embedder=ColorEmbedder
    )
    assert (report["videos_ok"], report["videos_failed"]) == (3, 1)
    assert report["segments"] == 9 and report["points"] == 9 and report["points_written"] == 9
    lake = settings.data_dir / "lake"
    assert (lake / "videos").is_dir() and (lake / "vectors").is_dir()

    store = QdrantStore.from_settings(settings)
    try:
        assert store.count() == 9
        hits = store.search(np.array([0, 0, 1], np.float32), 3)  # blue = last second of each
        assert {h.payload["start"] for h in hits} == {2.0}
    finally:
        store.close()

    stats = jobs.stats_job(spark, settings)
    [overview] = stats["overview"]
    assert (overview["videos"], overview["ok"], overview["failed"]) == (4, 3, 1)
    assert stats["frames"][0]["frames"] == 18
    assert stats["points_per_model"] == [{"model": "fake/color", "points": 9}]


def test_exact_knn_matches_numpy(spark):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(500, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    df = spark.createDataFrame(
        [(str(i), v.tolist()) for i, v in enumerate(vecs)], "point_id string, vector array<float>"
    ).repartition(5)
    queries = vecs[:4]
    result = jobs.exact_knn(spark, df, queries, k=5)
    truth = np.argsort(-(vecs @ queries.T), axis=0)[:5].T
    for q in range(4):
        assert [pid for _, pid in result[q]] == [str(i) for i in truth[q]]


def test_stream_indexes_dropped_videos(spark, settings):
    from svs.spark.streaming import run_stream

    inbox = settings.data_dir / "inbox"
    inbox.mkdir()
    make_video(inbox / "new.mp4", seconds=3)
    (inbox / "notes.txt").write_text("ignored: not a video")
    run_stream(spark, inbox, settings, once=True, make_embedder=ColorEmbedder)

    videos = spark.read.parquet(str(settings.data_dir / "lake" / "videos"))
    assert [r.title for r in videos.collect()] == ["new"]
    store = QdrantStore.from_settings(settings)
    try:
        assert store.count() == 3
    finally:
        store.close()

    # a second run: the checkpoint remembers the file, nothing is indexed twice
    run_stream(spark, inbox, settings, once=True, make_embedder=ColorEmbedder)
    assert spark.read.parquet(str(settings.data_dir / "lake" / "videos")).count() == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
