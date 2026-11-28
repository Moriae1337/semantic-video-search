"""C3: HTTP search API (FastAPI) with the Gradio UI (D3) mounted at /ui.

    uvicorn svs.api:app --port 8000          # then open http://localhost:8000/ui

Endpoints:
  POST /search   SearchRequest -> SearchResponse
  GET  /health   is the index reachable, how many points
  GET  /media/…  frames, thumbnails and source videos (files under SVS_DATA_DIR)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from svs.config import Settings, get_settings
from svs.schemas import SearchRequest, SearchResponse, SearchResult, Video
from svs.search import Searcher, SegmentHit

log = logging.getLogger("svs.api")

MEDIA = "/media"


def media_url(rel_path: str) -> str:
    """URL of a file under SVS_DATA_DIR. Paths in the index are relative to it, with '/'."""
    return f"{MEDIA}/{quote(rel_path.replace(chr(92), '/'))}"


class SearchService:
    """Turns raw hits into API results: adds titles and media URLs. Shared by the API and the UI."""

    def __init__(self, searcher: Searcher):
        self.searcher = searcher
        self.settings = searcher.settings
        self._video = lru_cache(maxsize=4096)(self._load_video)

    def _load_video(self, video_id: str) -> Video | None:
        from svs.ingest.process import load_processed

        processed = load_processed(video_id, self.settings)
        return processed.video if processed else None

    def to_result(self, h: SegmentHit) -> SearchResult:
        video = self._video(h.video_id)
        # Media fragment "#t=start,end": the browser seeks to the moment and stops at its end.
        clip = f"{media_url(video.path)}#t={h.start:.2f},{h.end:.2f}" if video else ""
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
    settings: Settings | None = None, searcher: Searcher | None = None, ui: bool = True
) -> FastAPI:
    """Build the app. Tests pass a `searcher` with a fake model; by default one is created
    at startup (loads CLIP once, connects to Qdrant) and closed at shutdown."""
    s = settings or (searcher.settings if searcher else get_settings())
    state: dict[str, SearchService] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own = searcher is None
        service = SearchService(searcher or Searcher(s))
        state["service"] = service
        log.info("ready: %s, collection %s", service.searcher.embedder.model_tag, s.collection_name)
        try:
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

    # Only these two folders are served: never .env, the Qdrant files or reports.
    for sub in ("frames", "raw"):
        folder = s.data_dir / sub
        folder.mkdir(parents=True, exist_ok=True)
        app.mount(f"{MEDIA}/{sub}", StaticFiles(directory=folder), name=f"media-{sub}")

    if ui:
        import gradio as gr

        from svs.ui import build_ui

        app = gr.mount_gradio_app(app, build_ui(service), path="/ui")

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/ui")

    return app


def __getattr__(name: str):
    """`uvicorn svs.api:app` builds the real app lazily, so importing this module stays cheap."""
    if name == "app":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        return create_app()
    raise AttributeError(name)
