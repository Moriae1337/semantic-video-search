"""MCP server: lets an AI agent (Claude Desktop, Claude Code, ...) search the video library.

    python -m svs.mcp_server --project-dir C:/Projects/semantic-video-search

Transport is stdio: the agent's app starts this process and talks JSON-RPC over stdin/stdout.
So nothing may be printed to stdout; logs go to stderr.

Tools return text (titles, timestamps, scores, links) plus the thumbnails as images, so an agent
that can see images can check the hits itself and drop the bad ones.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer

from svs.config import Settings, get_settings
from svs.schemas import SearchRequest, SearchResponse, SearchResult

log = logging.getLogger("svs.mcp")

MAX_K = 12  # images per answer: enough to choose from, small enough for the agent's context

INSTRUCTIONS = """\
Search a library of short video clips (MSR-VTT: ~10k YouTube clips, 41 hours) by meaning.
The index is CLIP: queries must be in English and describe what is visible
("a chef chopping onions", not "cooking tips"). Translate and rephrase the user's request.
Each hit is a 5-second moment with a score (cosine similarity; ~0.25-0.35 is a good match).
Look at the thumbnails, drop hits that don't fit, and try other phrasings if results are weak.
"""


class LazyService:
    """Load CLIP and connect to Qdrant on the first tool call, not at startup.
    The agent's app expects a fast handshake; loading the model takes a few seconds."""

    def __init__(self, factory: Callable):
        self._factory = factory
        self._service = None
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """Start loading in the background, so the first search doesn't wait ~30 s."""

        def run():
            try:
                self()
            except Exception:
                log.exception("warm-up failed; the first tool call will retry")

        threading.Thread(target=run, name="svs-warmup", daemon=True).start()

    def __call__(self):
        if self._service is None:
            with self._lock:
                if self._service is None:
                    self._service = self._factory()
        return self._service


def _fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:04.1f}"


def describe(rank: int, r: SearchResult, base_url: str) -> str:
    line = (
        f"{rank}. {r.video_title or r.video_id}  {_fmt(r.start)}-{_fmt(r.end)}  "
        f"score {r.score:.3f}  [video_id {r.video_id}]"
    )
    if r.clip_url:
        line += f"\n   play: {base_url}{r.clip_url}"
    return line


def public_base_url(settings: Settings) -> str:
    """Links in answers must open outside this machine: the public host when deployed."""
    if settings.public_host:
        return f"https://{settings.public_host}"
    return settings.api_base_url.rstrip("/")


def build_server(get_service: Callable, settings: Settings) -> MCPServer:
    server = MCPServer("semantic-video-search", instructions=INSTRUCTIONS)
    base_url = public_base_url(settings)

    def answer(resp: SearchResponse, with_images: bool) -> list:
        if not resp.results:
            return [f'No results for "{resp.query}".']
        head = f'"{resp.query}": {len(resp.results)} moments ({resp.took_ms:.0f} ms, {resp.model})'
        out: list = [head]
        for rank, r in enumerate(resp.results, 1):
            out.append(describe(rank, r, base_url))
            thumb = settings.data_dir / r.thumbnail_url.removeprefix("/media/")
            if with_images and thumb.is_file():
                out.append(Image(path=thumb))
        return out

    @server.tool()
    def search_videos(query: str, k: int = 6, with_images: bool = True) -> list:
        """Find moments in the video library that match an English description of what is
        visible. Returns ranked 5-second moments (title, time range, score, play link) and their
        thumbnails. k: number of moments, 1-12."""
        k = max(1, min(int(k), MAX_K))
        resp = get_service().search(SearchRequest(query=query.strip()[:500], k=k))
        return answer(resp, with_images)

    @server.tool()
    def search_in_video(video_id: str, query: str, k: int = 3) -> list:
        """Find the best moments for a query inside one video (video_id from search_videos)."""
        k = max(1, min(int(k), MAX_K))
        req = SearchRequest(query=query.strip()[:500], k=k, video_id=video_id)
        return answer(get_service().search(req), with_images=True)

    @server.tool()
    def library_info() -> str:
        """What is indexed: model, number of searchable moments, vector collection."""
        svc = get_service()
        return (
            f"model {svc.searcher.embedder.model_tag}, "
            f"{svc.searcher.store.count()} indexed moments, "
            f"collection {settings.collection_name}"
        )

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MCP server for semantic video search (stdio).")
    parser.add_argument(
        "--project-dir",
        type=Path,
        help="Folder with .env (agent apps start servers from their own working directory)",
    )
    args = parser.parse_args(argv)
    if args.project_dir:
        os.chdir(args.project_dir)
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s"
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per Qdrant request otherwise

    settings = get_settings()

    def factory():
        from svs.api import SearchService
        from svs.search import Searcher

        log.info("loading model and connecting to %s", settings.collection_name)
        return SearchService(Searcher(settings))

    service = LazyService(factory)
    service.warm_up()
    build_server(service, settings).run("stdio")


if __name__ == "__main__":
    main()
