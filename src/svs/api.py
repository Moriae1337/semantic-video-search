"""C3: HTTP search API (FastAPI), the TypeScript web UI (D3) at / and Gradio at /ui.

    uvicorn svs.api:app --port 8000          # then open http://localhost:8000

Endpoints:
  POST /search          SearchRequest -> SearchResponse
  POST /videos          multipart upload -> VideoStatus (processing runs in the background)
  GET  /videos          every upload this process knows about, newest first
  GET  /videos/{id}     VideoStatus: queued | processing | indexing | done | failed
  GET  /health          is the index reachable, how many points
  GET  /media/…         frames, thumbnails and source videos (files under SVS_DATA_DIR)
"""

from __future__ import annotations

import logging
import re
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from svs.config import Settings, get_settings
from svs.jobs import IngestJobs
from svs.schemas import (
    JobStatus,
    SearchRequest,
    SearchResponse,
    SearchResult,
    Video,
    VideoStatus,
    make_video_id,
)
from svs.search import Searcher, SegmentHit

log = logging.getLogger("svs.api")

MEDIA = "/media"
UPLOAD_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
CHUNK = 1 << 20  # 1 MiB


def safe_filename(raw: str | None) -> str:
    """Upload name reduced to a plain file name: no folders, no surprises on disk.

    The video id comes from this name (see `make_video_id`), so two uploads of the same name are
    the same video: the file is overwritten and its points are re-written, never duplicated.
    """
    name = Path((raw or "").replace("\\", "/")).name
    name = re.sub(r"[^\w.\- ]+", "_", name).strip(" .")
    return name[:120]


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

    def forget_videos(self) -> None:
        """Drop the title/path cache: a video just indexed must not stay cached as missing."""
        self._video.cache_clear()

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
    state: dict[str, object] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own = searcher is None
        svc = SearchService(searcher or Searcher(s))
        jobs = IngestJobs(s, svc.searcher.embedder, svc.searcher.store, svc.forget_videos)
        state["service"], state["jobs"] = svc, jobs
        log.info("ready: %s, collection %s", svc.searcher.embedder.model_tag, s.collection_name)
        try:
            yield
        finally:
            jobs.close()
            if own:
                svc.searcher.close()

    app = FastAPI(title="Semantic Video Search", version="0.1.0", lifespan=lifespan)

    def service() -> SearchService:
        if "service" not in state:  # lifespan didn't run (shouldn't happen under uvicorn)
            raise HTTPException(503, "search is not ready yet")
        return state["service"]  # type: ignore[return-value]

    def jobs() -> IngestJobs:
        if "jobs" not in state:
            raise HTTPException(503, "upload is not ready yet")
        return state["jobs"]  # type: ignore[return-value]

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

    @app.post("/videos", response_model=VideoStatus, status_code=202)
    async def upload_video(file: UploadFile) -> VideoStatus:
        """Save a video and queue it for processing. Poll GET /videos/{video_id} for the status.

        The response arrives as soon as the file is on disk; cutting, embedding and indexing
        happen in a background worker, so the API keeps answering searches meanwhile.
        """
        name = safe_filename(file.filename)
        if not name or "." not in name:
            raise HTTPException(422, "the upload needs a file name with an extension")
        suffix = Path(name).suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            allowed = ", ".join(sorted(UPLOAD_SUFFIXES))
            raise HTTPException(415, f"{suffix or 'this'} is not a video file; use {allowed}")

        video_id = make_video_id(name)
        queue = jobs()
        running = queue.get(video_id)
        if running is not None and running.active:  # same name, still being processed
            return running.to_schema()

        s.uploads_dir.mkdir(parents=True, exist_ok=True)
        target = s.uploads_dir / name
        limit = int(s.max_upload_mb * 1024 * 1024)
        size = 0
        try:
            with target.open("wb") as out:
                while chunk := await file.read(CHUNK):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(
                            413, f"the file is larger than {s.max_upload_mb:.0f} MB"
                        )
                    out.write(chunk)
        except HTTPException:
            target.unlink(missing_ok=True)
            raise
        except OSError as e:
            target.unlink(missing_ok=True)
            raise HTTPException(500, f"could not save the upload: {e}") from e
        if size == 0:
            target.unlink(missing_ok=True)
            raise HTTPException(422, "the file is empty")

        log.info("upload %s (%.1f MB) -> %s", name, size / 1e6, video_id)
        return queue.submit(target, video_id, name).to_schema()

    @app.get("/videos", response_model=list[VideoStatus])
    def list_videos() -> list[VideoStatus]:
        """Uploads this process has seen, newest first. Empty again after a restart."""
        return [job.to_schema() for job in jobs().all()]

    @app.get("/videos/{video_id}", response_model=VideoStatus)
    def video_status(video_id: str) -> VideoStatus:
        """Where an uploaded video is. Videos indexed earlier report `done` straight from disk."""
        job = jobs().get(video_id)
        if job is not None:
            return job.to_schema()

        from svs.ingest.process import load_processed

        processed = load_processed(video_id, s)  # indexed before this process started
        if processed is None:
            raise HTTPException(404, f"no video {video_id!r}")
        return VideoStatus(
            video_id=video_id,
            filename=Path(processed.video.path).name,
            title=processed.video.title,
            status=JobStatus.done,
            message="already processed",
            segments=len(processed.segments),
            duration=processed.video.duration,
        )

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

    # The built TypeScript UI (web/dist) takes over "/". Mounted last, so it catches only what
    # no API route matched. Without a build, "/" falls back to Gradio.
    web = s.web_dir
    if web is not None and (web / "index.html").is_file():
        log.info("web UI: %s", web.resolve())
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    elif ui:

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
