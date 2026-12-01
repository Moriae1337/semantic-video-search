"""C3: HTTP search API (FastAPI), the TypeScript web UI (D3) at / and Gradio at /ui.

    uvicorn svs.api:app --port 8000          # then open http://localhost:8000

Endpoints:
  POST /search          SearchRequest -> SearchResponse
  POST /videos          multipart upload -> VideoStatus (processing runs in the background)
  GET  /videos          every upload this process knows about, newest first
  GET  /videos/{id}     VideoStatus: queued | processing | indexing | done | failed
  GET  /health          is the index reachable, how many points
  GET  /clip/{video_id} redirect to a playable source video (local file or signed R2 link)
  GET  /media/…         frames, thumbnails and source videos (files under SVS_DATA_DIR)
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from svs.clips import ClipStore, clip_store, object_key
from svs.config import Settings, get_settings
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

if TYPE_CHECKING:
    from svs.jobs import IngestJobs

log = logging.getLogger("svs.api")

MEDIA = "/media"
# Served read-only under /media, never the whole data dir (.env, the Qdrant files, reports).
# `sample` is here because `python -m svs.ingest data/sample` is the documented dev flow.
MEDIA_DIRS = ("frames", "raw", "sample")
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

    def __init__(self, searcher: Searcher, clips: ClipStore | None = None):
        self.searcher = searcher
        self.settings = searcher.settings
        self.clips = clips if clips is not None else clip_store(self.settings)
        self._video = lru_cache(maxsize=4096)(self._load_video)
        self._limiter = RateLimiter(self.settings.search_rate_per_minute)

    def _load_video(self, video_id: str) -> tuple[Video | None, bool]:
        """(video, is its source file here?). The deployed demo has no source videos."""
        from svs.manifest import load_processed

        processed = load_processed(video_id, self.settings)
        if processed is None:
            return None, False
        video = processed.video
        served = video.path.replace("\\", "/").split("/", 1)[0] in MEDIA_DIRS
        return video, served and (self.settings.data_dir / video.path).is_file()

    def forget_videos(self) -> None:
        """Drop the title/path cache: a video just indexed must not stay cached as missing."""
        self._video.cache_clear()

    def video(self, video_id: str) -> tuple[Video | None, bool]:
        return self._video(video_id)

    def to_result(self, h: SegmentHit) -> SearchResult:
        video, local = self._video(h.video_id)
        # Media fragment "#t=start,end": the browser seeks to the moment and stops at its end.
        # A fragment survives redirects, so /clip/... (-> signed R2 link) keeps it too.
        moment = f"#t={h.start:.2f},{h.end:.2f}"
        if local:
            clip = media_url(video.path) + moment  # type: ignore[union-attr]
        elif video is not None and self.clips is not None:
            clip = f"/clip/{quote(h.video_id)}" + moment
        else:
            clip = ""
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
    state: dict[str, object] = {}
    mcp_server = _build_mcp(s, lambda: service()) if mcp else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own = searcher is None
        if own:
            from svs.assets import ensure_assets

            ensure_assets(s)  # deployment: thumbnails + manifests from the HF Hub
        svc = SearchService(searcher or Searcher(s))
        state["service"] = svc
        jobs = _make_jobs(s, svc)  # None without PyAV: search works, uploads answer 503
        if jobs is not None:
            state["jobs"] = jobs
        log.info("ready: %s, collection %s", svc.searcher.embedder.model_tag, s.collection_name)
        try:
            if mcp_server is None:
                yield
            else:  # MCP over HTTP keeps sessions in a manager that must run alongside the app
                async with mcp_server.session_manager.run():
                    yield
        finally:
            if jobs is not None:
                jobs.close()
            if own:
                svc.searcher.close()

    app = FastAPI(title="Semantic Video Search", version="0.1.0", lifespan=lifespan)
    if s.cors_origin_list:  # the web UI on another origin (Cloudflare Pages)
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=s.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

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

        from svs.manifest import load_processed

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
            "uploads": "jobs" in state,  # False on the small server (no PyAV): hide uploads
            **_memory(),
        }

    @app.get("/clip/{video_id}", include_in_schema=False)
    def clip(video_id: str) -> RedirectResponse:
        """A stable link to a source video. Redirects to the file under /media or to a signed
        R2 link that lives `clip_link_ttl` s; append #t=start,end to open at a moment."""
        svc = service()
        video, local = svc.video(video_id)
        if video is None:
            raise HTTPException(404, f"no video {video_id!r}")
        if local:
            return RedirectResponse(media_url(video.path), status_code=302)
        if svc.clips is None:
            raise HTTPException(404, "source videos are not available on this server")
        url = svc.clips.signed_url(object_key(video_id, video.path))
        # The browser may reuse the redirect for a while, never past the link's lifetime.
        max_age = max(0, s.clip_link_ttl // 2)
        return RedirectResponse(
            url, status_code=302, headers={"Cache-Control": f"private, max-age={max_age}"}
        )

    if mcp_server is not None:
        # The MCP app's routes (POST/GET /mcp) join ours; one server, one port.
        app.router.routes.extend(_mcp_http_app(mcp_server, s).routes)

    for sub in MEDIA_DIRS:
        folder = s.data_dir / sub
        folder.mkdir(parents=True, exist_ok=True)
        app.mount(f"{MEDIA}/{sub}", StaticFiles(directory=folder), name=f"media-{sub}")

    if ui and s.ui_kind == "gradio":
        import gradio as gr

        from svs.ui import build_ui

        app = gr.mount_gradio_app(app, build_ui(service), path="/ui")

        @app.get("/ui", include_in_schema=False)
        def ui_root() -> RedirectResponse:
            return RedirectResponse("/ui/")

    elif ui:  # light page (no Gradio): for small servers

        @app.get("/ui", include_in_schema=False)
        def html_ui() -> FileResponse:
            return FileResponse(STATIC / "index.html")

    # The built TypeScript UI (web/dist) takes over "/". Mounted last, so it catches only what
    # no API route matched. Without a build, "/" falls back to the page at /ui.
    web = s.web_dir
    if web is not None and (web / "index.html").is_file():
        log.info("web UI: %s", web.resolve())
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    elif ui:

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/ui")

    return app


def _make_jobs(s: Settings, svc: SearchService) -> IngestJobs | None:
    """Background queue behind POST /videos, or None when PyAV is missing.

    The deployment image ships without a video decoder (it only answers queries), so uploads are
    unavailable there while search keeps working.
    """
    try:
        from svs.jobs import IngestJobs
    except ImportError:
        log.info("PyAV not installed: uploads are disabled")
        return None
    return IngestJobs(s, svc.searcher.embedder, svc.searcher.store, svc.forget_videos)


def _memory() -> dict:
    """Current and peak memory of this process, MB (Linux; empty elsewhere). For small servers."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB on Linux
        with open("/proc/self/statm") as f:
            rss_pages = int(f.read().split()[1])
        import os

        return {
            "rss_mb": round(rss_pages * os.sysconf("SC_PAGE_SIZE") / 2**20),
            "peak_mb": round(peak),
        }
    except (ImportError, OSError, ValueError):
        return {}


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
