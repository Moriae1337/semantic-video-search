"""Storage layer on random vectors: no model, no server (Qdrant in-memory mode)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from svs.config import Settings  # noqa: E402
from svs.embeddings import IndexPoint, l2_normalize  # noqa: E402
from svs.schemas import make_segment_id  # noqa: E402
from svs.store import QdrantStore  # noqa: E402

DIM = 16


def make_points(n: int, videos: int = 2, seed: int = 0) -> list[IndexPoint]:
    rng = np.random.default_rng(seed)
    vecs = l2_normalize(rng.normal(size=(n, DIM)))
    points = []
    for i, v in enumerate(vecs):
        video_id = f"{i % videos:016x}"
        sid = make_segment_id(video_id, i)
        points.append(IndexPoint(sid, v, {"segment_id": sid, "video_id": video_id, "index": i}))
    return points


@pytest.fixture
def store() -> QdrantStore:
    s = QdrantStore(QdrantClient(":memory:"), "test", batch_size=7)  # small batch: tests batching
    s.ensure_collection(DIM)
    return s


def test_upsert_and_count(store):
    store.upsert(make_points(50))
    assert store.count() == 50


def test_upsert_is_idempotent(store):
    pts = make_points(20)
    store.upsert(pts)
    store.upsert(pts)
    assert store.count() == 20


def test_nearest_neighbour_is_the_point_itself(store):
    pts = make_points(100)
    store.upsert(pts)
    hits = store.search(pts[42].vector, k=5)
    assert hits[0].id == pts[42].id
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)  # cosine of a vector with itself
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert hits[0].payload["index"] == 42


def test_matches_brute_force_numpy(store):
    """Qdrant must return the same top-k as an exact dot-product search."""
    pts = make_points(200)
    store.upsert(pts)
    query = l2_normalize(np.random.default_rng(1).normal(size=DIM))
    matrix = np.stack([p.vector for p in pts])
    expected = [pts[i].id for i in np.argsort(-(matrix @ query))[:10]]
    assert [h.id for h in store.search(query, k=10)] == expected


def test_filter_by_video(store):
    pts = make_points(60, videos=3)
    store.upsert(pts)
    vid = pts[1].payload["video_id"]
    hits = store.search(pts[0].vector, k=10, video_id=vid)
    assert len(hits) == 10
    assert {h.payload["video_id"] for h in hits} == {vid}


def test_wrong_dimension_is_rejected(store):
    with pytest.raises(ValueError, match="dim"):
        store.ensure_collection(DIM * 2)


def test_ensure_collection_twice_is_fine(store):
    store.upsert(make_points(5))
    store.ensure_collection(DIM)
    assert store.count() == 5


def test_from_settings_local_mode(tmp_path):
    settings = Settings(qdrant_path=tmp_path / "qdrant", _env_file=None)
    store = QdrantStore.from_settings(settings)
    assert store.collection == settings.collection_name
    store.ensure_collection(DIM)
    store.upsert(make_points(3))
    assert store.count() == 3
    store.close()


def test_iter_points_and_copy(store):
    from svs.store import copy_points

    pts = make_points(30)
    store.upsert(pts)
    pages = list(store.iter_points(batch=7))
    assert sum(len(p) for p in pages) == 30 and len(pages) == 5

    target = QdrantStore(QdrantClient(":memory:"), "copy")
    assert copy_points(store, target, batch=8) == 30
    assert copy_points(store, target, batch=8) == 30  # re-run overwrites, no duplicates
    assert target.count() == 30
    hit = target.search(pts[3].vector, k=1)[0]
    assert hit.id == pts[3].id and hit.payload == pts[3].payload


def test_api_key_is_secret():
    s = Settings(qdrant_api_key="super-secret", _env_file=None)
    assert "super-secret" not in repr(s) and "super-secret" not in str(s.model_dump())
    assert s.qdrant_api_key.get_secret_value() == "super-secret"
