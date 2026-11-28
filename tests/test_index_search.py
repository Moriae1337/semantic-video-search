"""Index + search end to end without a real model: A -> B -> C on synthetic colour videos."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("qdrant_client")

from PIL import Image  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from video_utils import make_video  # noqa: E402

from svs.config import Settings  # noqa: E402
from svs.embeddings import l2_normalize  # noqa: E402
from svs.index import index_videos, processed_video_ids  # noqa: E402
from svs.ingest.process import process_video  # noqa: E402
from svs.schemas import VectorMode, make_video_id  # noqa: E402
from svs.search import Searcher  # noqa: E402
from svs.store import QdrantStore  # noqa: E402

WORDS = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1]}


class ColorEmbedder:
    """Fake CLIP: image -> mean RGB, text "red"/"green"/"blue" -> that colour. Same space."""

    dim, model_tag = 3, "fake/color"

    def embed_images(self, images):
        means = [np.asarray(Image.open(p), dtype=np.float32).mean(axis=(0, 1)) for p in images]
        return l2_normalize(np.stack(means))

    def embed_text(self, texts):
        return l2_normalize(np.array([WORDS[t] for t in texts], dtype=np.float32))


def settings_for(tmp_path, mode: VectorMode) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        segment_seconds=1.0,
        frames_per_segment=2,
        vector_mode=mode,
        _env_file=None,
    )


@pytest.fixture(params=list(VectorMode))
def indexed(tmp_path, request):
    """Two 3 s videos (red, green, blue seconds) processed by zone A and indexed."""
    s = settings_for(tmp_path, request.param)
    (s.data_dir / "raw").mkdir(parents=True)
    for name in ["a.mp4", "b.mp4"]:
        process_video(make_video(s.data_dir / "raw" / name, seconds=3), s)
    store = QdrantStore(QdrantClient(":memory:"), "test")
    stats = index_videos(s, ColorEmbedder(), store, chunk_segments=2)  # small chunks: tests flush
    return s, store, stats


def test_index_counts(indexed):
    s, store, stats = indexed
    assert (stats.videos, stats.segments, stats.frames) == (2, 6, 12)
    per_segment = 1 if s.vector_mode == VectorMode.segment else 2
    assert stats.points == store.count() == 6 * per_segment


def test_reindex_does_not_duplicate(indexed):
    s, store, stats = indexed
    index_videos(s, ColorEmbedder(), store)
    assert store.count() == stats.points


@pytest.mark.parametrize("word, start", [("red", 0.0), ("green", 1.0), ("blue", 2.0)])
def test_query_finds_the_right_second(indexed, word, start):
    s, store, _ = indexed
    hits = Searcher(s, ColorEmbedder(), store).search(word, k=2)
    assert len(hits) == 2
    assert {h.start for h in hits} == {start}  # that second, in both videos
    assert len({h.segment_id for h in hits}) == 2  # frame mode: grouped, no duplicate segments


def test_filter_by_video(indexed):
    s, store, _ = indexed
    vid = make_video_id("b.mp4")
    hits = Searcher(s, ColorEmbedder(), store).search("blue", k=5, video_id=vid)
    assert {h.video_id for h in hits} == {vid}


def test_processed_video_ids(indexed):
    s, _, _ = indexed
    assert processed_video_ids(s) == sorted([make_video_id("a.mp4"), make_video_id("b.mp4")])
