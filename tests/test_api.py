"""C3/D3: HTTP API and UI on top of a tiny synthetic index (fake model, in-memory Qdrant)."""

from __future__ import annotations

import pytest

pytest.importorskip("av")
pytest.importorskip("qdrant_client")
pytest.importorskip("fastapi")

from fakes import ColorEmbedder  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from video_utils import make_video  # noqa: E402

from svs.api import create_app, media_url  # noqa: E402
from svs.config import Settings  # noqa: E402
from svs.index import index_videos  # noqa: E402
from svs.ingest.process import process_video  # noqa: E402
from svs.search import Searcher  # noqa: E402
from svs.store import QdrantStore  # noqa: E402


@pytest.fixture
def searcher(tmp_path):
    s = Settings(
        data_dir=tmp_path / "data", segment_seconds=1.0, frames_per_segment=2, _env_file=None
    )
    (s.data_dir / "raw").mkdir(parents=True)
    process_video(make_video(s.data_dir / "raw" / "a.mp4", seconds=3), s)
    store = QdrantStore(QdrantClient(":memory:"), "test")
    index_videos(s, ColorEmbedder(), store)
    return Searcher(s, ColorEmbedder(), store)


@pytest.fixture
def client(searcher):
    with TestClient(create_app(searcher=searcher, ui=False)) as c:  # `with` runs the lifespan
        yield c


def test_search_returns_moment_with_media_urls(client):
    r = client.post("/search", json={"query": "green", "k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fake/color"
    [hit] = body["results"]
    assert (hit["start"], hit["end"], hit["video_title"]) == (1.0, 2.0, "a")
    assert hit["clip_url"] == "/media/raw/a.mp4#t=1.00,2.00"

    # both URLs are served by the app itself
    thumb = client.get(hit["thumbnail_url"])
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    video = client.get(hit["clip_url"].split("#")[0], headers={"Range": "bytes=0-99"})
    assert video.status_code == 206 and len(video.content) == 100  # seeking needs ranges


@pytest.mark.parametrize(
    "body", [{"query": ""}, {"query": "   "}, {"query": "red", "k": 0}, {"query": "x" * 501}]
)
def test_bad_requests_are_422(client, body):
    assert client.post("/search", json=body).status_code == 422


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["points"] == 3


def test_backend_failure_is_503(client, searcher, monkeypatch):
    def boom(*a, **kw):
        raise ConnectionError("qdrant is down")

    monkeypatch.setattr(searcher.store, "search", boom)
    r = client.post("/search", json={"query": "red"})
    assert r.status_code == 503
    assert "ConnectionError" in r.json()["detail"]


def test_only_media_folders_are_served(client, searcher):
    (searcher.settings.data_dir / "secret.txt").write_text("x")
    assert client.get("/media/secret.txt").status_code == 404
    assert client.get("/media/frames/../secret.txt").status_code == 404


def test_media_url_quotes_and_uses_slashes():
    assert media_url("raw\\my clip.mp4") == "/media/raw/my%20clip.mp4"


def test_ui_is_mounted(searcher):
    pytest.importorskip("gradio")
    with TestClient(create_app(searcher=searcher)) as c:
        assert c.get("/ui/").status_code == 200
        assert c.get("/", follow_redirects=False).headers["location"] == "/ui"


def test_ui_renders_cards(searcher):
    pytest.importorskip("gradio")
    from svs.api import SearchService
    from svs.schemas import SearchRequest
    from svs.ui import render

    html = render(SearchService(searcher).search(SearchRequest(query="blue", k=1)))
    assert html.count('class="svs-card"') == 1  # k=1
    assert "#t=2.00,3.00" in html and 'poster="/media/frames/' in html
