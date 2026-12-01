"""C3/D3: HTTP API and UI on top of a tiny synthetic index (fake model, in-memory Qdrant)."""

from __future__ import annotations

import time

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
        data_dir=tmp_path / "data",
        segment_seconds=1.0,
        frames_per_segment=2,
        web_dir=None,  # the repo's own web/dist must not leak into these tests
        _env_file=None,
    )
    (s.data_dir / "raw").mkdir(parents=True)
    process_video(make_video(s.data_dir / "raw" / "a.mp4", seconds=3), s)
    store = QdrantStore(QdrantClient(":memory:"), "test")
    index_videos(s, ColorEmbedder(), store)
    return Searcher(s, ColorEmbedder(), store)


@pytest.fixture
def client(searcher):
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:  # runs lifespan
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


def wait_for_status(client, video_id: str, final=("done", "failed"), timeout: float = 30.0) -> dict:
    """Poll GET /videos/{id} the way the web UI does, until the job stops moving."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/videos/{video_id}").json()
        if body["status"] in final:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job for {video_id} is still {body['status']}")


def test_upload_is_processed_and_becomes_searchable(client, searcher, tmp_path):
    before = client.get("/health").json()["points"]
    path = make_video(tmp_path / "beach.mp4", seconds=2)

    with path.open("rb") as f:
        r = client.post("/videos", files={"file": ("beach.mp4", f, "video/mp4")})
    assert r.status_code == 202
    queued = r.json()
    assert queued["status"] in ("queued", "processing", "indexing", "done")
    assert queued["filename"] == "beach.mp4"

    done = wait_for_status(client, queued["video_id"])
    assert done["status"] == "done", done["error"]
    assert done["segments"] == 2 and done["title"] == "beach"

    assert client.get("/health").json()["points"] == before + 2
    # the new video is in the index and its clip is served from the uploads folder
    body = {"query": "red", "k": 1, "video_id": queued["video_id"]}
    [hit] = client.post("/search", json=body).json()["results"]
    assert hit["clip_url"].startswith("/media/raw/uploads/beach.mp4#t=")
    assert client.get(hit["thumbnail_url"]).status_code == 200


def test_uploads_are_listed(client, tmp_path):
    path = make_video(tmp_path / "listed.mp4", seconds=1)
    with path.open("rb") as f:
        video_id = client.post("/videos", files={"file": ("listed.mp4", f, "video/mp4")}).json()[
            "video_id"
        ]
    wait_for_status(client, video_id)
    assert [v["video_id"] for v in client.get("/videos").json()] == [video_id]


def test_broken_file_fails_the_job_not_the_request(client, tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video at all")
    with path.open("rb") as f:
        r = client.post("/videos", files={"file": ("broken.mp4", f, "video/mp4")})
    assert r.status_code == 202

    failed = wait_for_status(client, r.json()["video_id"])
    assert failed["status"] == "failed" and "cannot open" in failed["error"]


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("notes.txt", b"hello", 415),  # not a video
        ("noextension", b"hello", 422),
        ("empty.mp4", b"", 422),
    ],
)
def test_bad_uploads_are_rejected(client, name, content, status):
    r = client.post("/videos", files={"file": (name, content, "application/octet-stream")})
    assert r.status_code == status


def test_upload_over_the_size_limit_is_413(client, searcher, tmp_path, monkeypatch):
    monkeypatch.setattr(searcher.settings, "max_upload_mb", 0.001)  # 1 KB
    r = client.post("/videos", files={"file": ("big.mp4", b"x" * 5000, "video/mp4")})
    assert r.status_code == 413
    assert not (searcher.settings.uploads_dir / "big.mp4").exists()  # partial file cleaned up


def test_status_of_an_unknown_video_is_404(client):
    assert client.get("/videos/0123456789abcdef").status_code == 404


def test_status_of_a_video_indexed_earlier_comes_from_disk(client, searcher):
    """No job in memory (the API was restarted), but the manifest says it is processed."""
    from svs.schemas import make_video_id

    body = client.get(f"/videos/{make_video_id('a.mp4')}").json()
    assert (body["status"], body["segments"], body["title"]) == ("done", 3, "a")


def test_ui_is_mounted(searcher):
    pytest.importorskip("gradio")
    with TestClient(create_app(searcher=searcher)) as c:
        assert c.get("/ui/").status_code == 200
        assert c.get("/", follow_redirects=False).headers["location"] == "/ui"


def test_built_web_ui_takes_over_the_root(searcher, tmp_path):
    """With web/dist built, "/" serves the TypeScript UI and the API routes still win."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>svs</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("export {}", encoding="utf-8")
    searcher.settings.web_dir = dist

    with TestClient(create_app(searcher=searcher, ui=False)) as c:
        assert c.get("/").text.startswith("<!doctype html>")
        assert c.get("/assets/app.js").status_code == 200
        assert c.get("/health").status_code == 200
        assert c.post("/search", json={"query": "red", "k": 1}).status_code == 200


def test_ui_path_works_behind_the_web_ui(searcher, tmp_path):
    """With web/dist mounted at "/", the bare "/ui" must still reach Gradio, not 404."""
    pytest.importorskip("gradio")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>svs</title>", encoding="utf-8")
    searcher.settings.web_dir = dist

    with TestClient(create_app(searcher=searcher)) as c:
        assert c.get("/", follow_redirects=False).text.startswith("<!doctype html>")
        assert c.get("/ui/").status_code == 200
        assert c.get("/ui", follow_redirects=False).headers["location"] == "/ui/"
        assert c.get("/ui").status_code == 200


def test_ui_renders_cards(searcher):
    pytest.importorskip("gradio")
    from svs.api import SearchService
    from svs.schemas import SearchRequest
    from svs.ui import render

    html = render(SearchService(searcher).search(SearchRequest(query="blue", k=1)))
    assert html.count('class="svs-card"') == 1  # k=1
    assert "#t=2.00,3.00" in html and 'poster="/media/frames/' in html


def test_without_source_video_clip_url_is_empty(searcher):
    # the deployed demo has thumbnails but no source videos
    (searcher.settings.data_dir / "raw" / "a.mp4").unlink()
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        [hit] = c.post("/search", json={"query": "green", "k": 1}).json()["results"]
    assert hit["clip_url"] == ""
    assert hit["thumbnail_url"].startswith("/media/frames/")


def _one_video_index(data_dir, folder: str):
    """A one-video index with the clip in `data_dir/folder`, the way ingest leaves it."""
    s = Settings(
        data_dir=data_dir,
        segment_seconds=1.0,
        frames_per_segment=2,
        web_dir=None,
        _env_file=None,
    )
    (s.data_dir / folder).mkdir(parents=True)
    process_video(make_video(s.data_dir / folder / "a.mp4", seconds=3), s)
    store = QdrantStore(QdrantClient(":memory:"), "test")
    index_videos(s, ColorEmbedder(), store)
    return Searcher(s, ColorEmbedder(), store)


def test_clips_ingested_from_the_sample_folder_are_playable(tmp_path):
    """`python -m svs.ingest data/sample` is the documented dev flow: its clips need a URL."""
    searcher = _one_video_index(tmp_path / "data", "sample")
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        [hit] = c.post("/search", json={"query": "green", "k": 1}).json()["results"]
        assert hit["clip_url"] == "/media/sample/a.mp4#t=1.00,2.00"
        assert c.get(hit["clip_url"].split("#")[0]).status_code == 200


def test_a_clip_outside_the_served_folders_has_no_url(tmp_path):
    """Not served = not playable: the UI shows the thumbnail instead of a dead player."""
    searcher = _one_video_index(tmp_path / "data", "elsewhere")
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        [hit] = c.post("/search", json={"query": "green", "k": 1}).json()["results"]
        assert hit["clip_url"] == ""
        assert c.get(hit["thumbnail_url"]).status_code == 200


def _with_r2(settings):
    from pydantic import SecretStr

    settings.r2_endpoint = "https://acc123.r2.cloudflarestorage.com"
    settings.r2_access_key_id = "test-key"
    settings.r2_secret_access_key = SecretStr("test-secret")  # signing is offline: no network


def test_clip_link_redirects_to_a_signed_r2_url(searcher):
    (searcher.settings.data_dir / "raw" / "a.mp4").unlink()  # the server has no source file
    _with_r2(searcher.settings)
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        [hit] = c.post("/search", json={"query": "green", "k": 1}).json()["results"]
        assert hit["clip_url"] == f"/clip/{hit['video_id']}#t=1.00,2.00"
        r = c.get(hit["clip_url"].split("#")[0], follow_redirects=False)
    assert r.status_code == 302
    url = r.headers["location"]
    assert url.startswith("https://acc123.r2.cloudflarestorage.com/svs-videos/videos/")
    assert f"{hit['video_id']}.mp4?" in url and "X-Amz-Signature=" in url
    assert "X-Amz-Expires=3600" in url
    assert r.headers["cache-control"] == "private, max-age=1800"


def test_clip_link_prefers_the_local_file(searcher):
    _with_r2(searcher.settings)
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        [hit] = c.post("/search", json={"query": "green", "k": 1}).json()["results"]
        assert hit["clip_url"].startswith("/media/raw/a.mp4#")
        r = c.get(f"/clip/{hit['video_id']}", follow_redirects=False)
        assert (r.status_code, r.headers["location"]) == (302, "/media/raw/a.mp4")


def test_clip_link_404s(searcher):
    (searcher.settings.data_dir / "raw" / "a.mp4").unlink()
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        assert c.get("/clip/nope", follow_redirects=False).status_code == 404
        [hit] = c.post("/search", json={"query": "green", "k": 1}).json()["results"]
        # no file here and no R2: nothing to play
        assert c.get(f"/clip/{hit['video_id']}", follow_redirects=False).status_code == 404


def test_cors_allows_only_the_configured_web_ui(searcher):
    searcher.settings.cors_origins = "https://svs.pages.dev/, http://localhost:5173"
    preflight = {"access-control-request-method": "POST"}
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        ok = c.options("/search", headers={"origin": "https://svs.pages.dev", **preflight})
        bad = c.options("/search", headers={"origin": "https://evil.example", **preflight})
        get = c.get("/health", headers={"origin": "https://svs.pages.dev"})
    assert ok.headers["access-control-allow-origin"] == "https://svs.pages.dev"
    assert "access-control-allow-origin" not in bad.headers
    assert get.headers["access-control-allow-origin"] == "https://svs.pages.dev"


def test_health_says_whether_uploads_work(client):
    assert client.get("/health").json()["uploads"] is True  # PyAV is installed here


def test_rate_limit_is_429(searcher):
    searcher.settings.search_rate_per_minute = 2
    with TestClient(create_app(searcher=searcher, ui=False, mcp=False)) as c:
        codes = [c.post("/search", json={"query": "red"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limiter_window():
    from svs.api import RateLimiter

    assert all(RateLimiter(0).allow() for _ in range(100))  # 0 = off
    lim = RateLimiter(1)
    assert lim.allow() and not lim.allow()
    lim._calls[0] -= 61  # pretend the first call was over a minute ago
    assert lim.allow()


def test_mcp_over_http(searcher):
    pytest.importorskip("mcp")
    headers = {"accept": "application/json, text/event-stream"}

    def rpc(c, method, params, id_=1):
        body = {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}
        r = c.post("/mcp", json=body, headers=headers)
        assert r.status_code == 200, r.text
        return r.json()["result"]

    with TestClient(create_app(searcher=searcher, ui=False)) as c:
        init = rpc(
            c,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        )
        assert init["serverInfo"]["name"] == "semantic-video-search"
        tools = rpc(c, "tools/list", {}, 2)["tools"]
        assert {t["name"] for t in tools} >= {"search_videos"}
        out = rpc(c, "tools/call", {"name": "search_videos", "arguments": {"query": "blue"}}, 3)
        kinds = {x["type"] for x in out["content"]}
        assert kinds == {"text", "image"}

        # a foreign Host header is refused (DNS rebinding protection)
        bad = c.post("/mcp", json={}, headers={**headers, "host": "evil.example"})
        assert bad.status_code in (403, 421)


def test_server_code_needs_no_av_torch_gradio_or_boto3():
    """The Render image has none of them (boto3 alone would take ~50 MB of its 512):
    importing the serving path, signed video links included, must not pull them in."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "for m in ('av', 'torch', 'open_clip', 'gradio', 'boto3', 'botocore'):\n"
        "    sys.modules[m] = None\n"
        "from svs.api import SearchService, create_app\n"
        "from svs.manifest import load_processed\n"
        "import svs.assets, svs.clips, svs.onnx_text, svs.search, svs.embeddings\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
