"""C3: HTTP search API (FastAPI) with the Gradio UI (D3) mounted at /ui.

    uvicorn svs.api:app --port 8000          # then open http://localhost:8000/ui

Endpoints:
  POST /search   SearchRequest -> SearchResponse
  GET  /health   is the index reachable, how many points
  GET  /media/…  frames, thumbnails and source videos (files under SVS_DATA_DIR)
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from svs.config import Settings, get_settings
from svs.schemas import SearchRequest, SearchResponse, SearchResult, Video
from svs.search import Searcher, SegmentHit

log = logging.getLogger("svs.api")

MEDIA = "/media"
STATIC = Path(__file__).parent / "static"


def media_url(rel_path: str) -> str:
    """URL of a file under SVS_DATA_DIR. Paths in the index are relative to it, with '/'."""
    return f"{MEDIA}/{quote(rel_path.replace(chr(92), '/'))}"


class RateLimiter:
    """At most `per_minute` calls in any 60 s window, for the whole server (0 = no limit).
    Protects the free tiers (CPU, Qdrant Cloud) of a public demo, not individual users."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            while self._calls and now - self._calls[0] >= 60:
                self._calls.popleft()
            if len(self._calls) >= self.per_minute:
                return False
            self._calls.append(now)
            return True


class SearchService:
    """Turns raw hits into API results: adds titles and media URLs. Shared by the API and the UI."""

    def __init__(self, searcher: Searcher):
        self.searcher = searcher
        self.settings = searcher.settings
        self._video = lru_cache(maxsize=4096)(self._load_video)
        self._limiter = RateLimiter(self.settings.search_rate_per_minute)

    def _load_video(self, video_id: str) -> tuple[Video | None, bool]:
        """(video, is its source file here?). The deployed demo has no source videos."""
        from svs.manifest import load_processed

        processed = load_processed(video_id, self.settings)
        if processed is None:
            return None, False
        video = processed.video
        return video, (self.settings.data_dir / video.path).is_file()

    def to_result(self, h: SegmentHit) -> SearchResult:
        video, playable = self._video(h.video_id)
        # Media fragment "#t=start,end": the browser seeks to the moment and stops at its end.
        clip = f"{media_url(video.path)}#t={h.start:.2f},{h.end:.2f}" if playable else ""
        return SearchResult(
            segment_id=h.segment_id,
            video_id=h.video_id,
            video_title=video.title if video else None,
            start=h.start,
            end=h.end,
            score=h.score,
            thumbnail_url=media_url(h.thumbnail_path),
            clip_url=clip,
            matched_frame_time=h.matched_frame_time,
        )

    def search(self, req: SearchRequest) -> SearchResponse:
        if not self._limiter.allow():
            raise HTTPException(429, "too many searches, try again in a minute")
        t0 = time.perf_counter()
        hits = self.searcher.search(req.query.strip(), req.k, req.video_id)
        took = (time.perf_counter() - t0) * 1000
        return SearchResponse(
            query=req.query,
            model=self.searcher.embedder.model_tag,
            took_ms=took,
            results=[self.to_result(h) for h in hits],
        )


def create_app(
    settings: Settings | None = None,
    searcher: Searcher | None = None,
    ui: bool = True,
    mcp: bool = True,
) -> FastAPI:
    """Build the app. Tests pass a `searcher` with a fake model; by default one is created
    at startup (loads CLIP once, connects to Qdrant) and closed at shutdown.
    `mcp`: also serve the MCP tools over HTTP at /mcp (if the `mcp` package is installed)."""
    s = settings or (searcher.settings if searcher else get_settings())
    state: dict[str, SearchService] = {}
    mcp_server = _build_mcp(s, lambda: service()) if mcp else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own = searcher is None
        if own:
            from svs.assets import ensure_assets

            ensure_assets(s)  # deployment: thumbnails + manifests from the HF Hub
        service = SearchService(searcher or Searcher(s))
        state["service"] = service
        log.info("ready: %s, collection %s", service.searcher.embedder.model_tag, s.collection_name)
        try:
            if mcp_server is None:
                yield
            else:  # MCP over HTTP keeps sessions in a manager that must run alongside the app
                async with mcp_server.session_manager.run():
                    yield
        finally:
            if own:
                service.searcher.close()

    app = FastAPI(title="Semantic Video Search", version="0.1.0", lifespan=lifespan)

    def service() -> SearchService:
        if "service" not in state:  # lifespan didn't run (shouldn't happen under uvicorn)
            raise HTTPException(503, "search is not ready yet")
        return state["service"]

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        # Plain `def`, not `async def`: CLIP and the Qdrant client block, so FastAPI runs this
        # in a thread pool and the event loop stays free for other requests.
        if not req.query.strip():
            raise HTTPException(422, "query is empty")
        try:
            return service().search(req)
        except HTTPException:
            raise
        except Exception as e:  # Qdrant down, collection missing, ...
            log.exception("search failed")
            raise HTTPException(503, f"search backend unavailable: {type(e).__name__}") from e

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict:
        """Liveness for the hosting platform: no Qdrant call, so frequent checks cost nothing."""
        return {"status": "ok" if "service" in state else "starting"}

    @app.get("/health")
    def health() -> dict:
        svc = service()
        try:
            points = svc.searcher.store.count()
        except Exception as e:
            raise HTTPException(503, f"index unavailable: {type(e).__name__}") from e
        return {
            "status": "ok",
            "model": svc.searcher.embedder.model_tag,
            "collection": s.collection_name,
            "points": points,
        }

    if mcp_server is not None:
        # The MCP app's routes (POST/GET /mcp) join ours; one server, one port.
        app.router.routes.extend(_mcp_http_app(mcp_server, s).routes)

    # Only these two folders are served: never .env, the Qdrant files or reports.
    for sub in ("frames", "raw"):
        folder = s.data_dir / sub
        folder.mkdir(parents=True, exist_ok=True)
        app.mount(f"{MEDIA}/{sub}", StaticFiles(directory=folder), name=f"media-{sub}")

    if ui and s.ui_kind == "gradio":
        import gradio as gr

        from svs.ui import build_ui

        app = gr.mount_gradio_app(app, build_ui(service), path="/ui")
    elif ui:  # light page (no Gradio): for small servers

        @app.get("/ui", include_in_schema=False)
        def html_ui() -> FileResponse:
            return FileResponse(STATIC / "index.html")

    if ui:

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/ui")

    return app


def _build_mcp(s: Settings, get_service):
    try:
        from svs.mcp_server import build_server
    except ImportError:  # `mcp` extra not installed
        log.info("mcp package not installed: /mcp disabled")
        return None
    return build_server(get_service, s)


def _mcp_http_app(server, s: Settings):
    from mcp.server.transport_security import TransportSecuritySettings

    # Host/Origin check against DNS rebinding: localhost always, plus the public host if set.
    hosts = ["127.0.0.1:*", "localhost:*", "testserver"]
    origins = ["http://127.0.0.1:*", "http://localhost:*"]
    if s.public_host:
        hosts.append(s.public_host)
        origins.append(f"https://{s.public_host}")
    return server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,  # no per-client state: each call stands alone, easy to scale
        json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins),
    )


def __getattr__(name: str):
    """`uvicorn svs.api:app` builds the real app lazily, so importing this module stays cheap."""
    if name == "app":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        return create_app()
    raise AttributeError(name)
