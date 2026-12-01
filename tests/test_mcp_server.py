"""MCP tools on a tiny synthetic index: what an agent gets back when it calls them."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp")
pytest.importorskip("av")
pytest.importorskip("qdrant_client")

from fakes import ColorEmbedder  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from video_utils import make_video  # noqa: E402

from svs.api import SearchService  # noqa: E402
from svs.config import Settings  # noqa: E402
from svs.index import index_videos  # noqa: E402
from svs.ingest.process import process_video  # noqa: E402
from svs.mcp_server import LazyService, build_server  # noqa: E402
from svs.search import Searcher  # noqa: E402
from svs.store import QdrantStore  # noqa: E402


@pytest.fixture
def server(tmp_path):
    s = Settings(
        data_dir=tmp_path / "data", segment_seconds=1.0, frames_per_segment=2, _env_file=None
    )
    (s.data_dir / "raw").mkdir(parents=True)
    for name in ["a.mp4", "b.mp4"]:
        process_video(make_video(s.data_dir / "raw" / name, seconds=3), s)
    store = QdrantStore(QdrantClient(":memory:"), "test")
    index_videos(s, ColorEmbedder(), store)
    service = SearchService(Searcher(s, ColorEmbedder(), store))
    return build_server(lambda: service, s)


def call(server, name, **args):
    result = asyncio.run(server.call_tool(name, args))
    assert not result.is_error, result
    return result.content


def test_tools_are_listed_with_descriptions(server):
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert set(tools) == {"search_videos", "search_in_video", "library_info"}
    assert "English" in tools["search_videos"].description
    assert "query" in tools["search_videos"].input_schema["required"]


def test_search_returns_text_and_thumbnails(server):
    content = call(server, "search_videos", query="green", k=2)
    texts = [c.text for c in content if c.type == "text"]
    images = [c for c in content if c.type == "image"]
    assert texts[0].startswith('"green": 2 moments')
    assert all("0:01.0-0:02.0" in t for t in texts[1:])  # the green second of both videos
    assert "play: http://localhost:8000/media/raw/" in texts[1]
    assert len(images) == 2 and images[0].mime_type == "image/jpeg"


def test_search_without_images_and_k_is_clamped(server):
    content = call(server, "search_videos", query="red", k=100, with_images=False)
    assert all(c.type == "text" for c in content)
    assert len(content) == 1 + 6  # header + all 6 segments (k clamped to 12, only 6 exist)


def test_search_in_one_video(server):
    first = call(server, "search_videos", query="blue", k=1, with_images=False)[1].text
    video_id = first.split("video_id ")[1].split("]")[0]
    content = call(server, "search_in_video", video_id=video_id, query="red", k=3)
    texts = [c.text for c in content if c.type == "text"][1:]
    assert len(texts) == 3 and all(video_id in t for t in texts)
    assert "0:00.0-0:01.0" in texts[0]


def test_library_info(server):
    [text] = call(server, "library_info")
    assert "6 indexed moments" in text.text and "fake/color" in text.text


def test_lazy_service_builds_once():
    calls = []
    lazy = LazyService(lambda: calls.append(1) or object())
    assert lazy() is lazy()
    assert calls == [1]


def test_warm_up_then_call_builds_once():
    import threading

    calls, ready = [], threading.Event()

    def factory():
        calls.append(1)
        ready.set()
        return object()

    lazy = LazyService(factory)
    lazy.warm_up()
    assert ready.wait(5)
    assert lazy() is lazy() and calls == [1]


def test_links_use_the_public_host_when_deployed(tmp_path):
    from svs.mcp_server import public_base_url

    local = Settings(data_dir=tmp_path, _env_file=None)
    deployed = Settings(data_dir=tmp_path, SVS_PUBLIC_HOST="svs.onrender.com", _env_file=None)
    assert public_base_url(local) == "http://localhost:8000"
    assert public_base_url(deployed) == "https://svs.onrender.com"
