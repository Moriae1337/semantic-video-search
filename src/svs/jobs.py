"""C3: uploaded video -> frames -> vectors -> index, in the background.

`POST /videos` saves the file and queues a job here; `GET /videos/{video_id}` reports its state,
which is what the web UI polls while it shows "processing".

One worker thread runs the whole pipeline, so two uploads never fight over the model, and search
keeps answering while a video is being processed. Jobs live in memory only: after a restart the
status of an already finished video is rebuilt from its manifest on disk (see `svs.api`).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from svs.config import Settings
from svs.embeddings import Embedder, segments_to_points
from svs.ingest.probe import IngestError
from svs.ingest.process import process_video
from svs.schemas import JobStatus, VideoStatus
from svs.store import VectorStore

log = logging.getLogger("svs.jobs")


@dataclass
class Job:
    """Mutable state of one upload. `to_schema()` is what the API returns."""

    video_id: str
    filename: str
    status: JobStatus = JobStatus.queued
    message: str = "waiting for the worker"
    title: str | None = None
    segments: int = 0
    duration: float | None = None
    error: str | None = None
    queued_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def active(self) -> bool:
        return self.status in (JobStatus.queued, JobStatus.processing, JobStatus.indexing)

    def to_schema(self) -> VideoStatus:
        return VideoStatus(
            video_id=self.video_id,
            filename=self.filename,
            title=self.title,
            status=self.status,
            message=self.message,
            segments=self.segments,
            duration=self.duration,
            error=self.error,
            elapsed_s=(self.updated_at - self.queued_at),
        )


class IngestJobs:
    """Background ingest queue shared by the API. Thread-safe; one worker by default."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: VectorStore,
        on_indexed: Callable[[], None] | None = None,
        max_workers: int = 1,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.on_indexed = on_indexed
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()  # guards _jobs
        self._write_lock = threading.Lock()  # one writer into the vector store at a time
        self._pool = ThreadPoolExecutor(max_workers, thread_name_prefix="svs-ingest")

    # ---- queue -------------------------------------------------------------

    def submit(self, path: Path, video_id: str, filename: str) -> Job:
        """Queue a saved file. A video already in the queue is returned as is, not queued twice."""
        with self._lock:
            existing = self._jobs.get(video_id)
            if existing is not None and existing.active:
                return existing
            job = Job(video_id=video_id, filename=filename)
            self._jobs[video_id] = job
        self._pool.submit(self._run, job, path)
        return job

    def get(self, video_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(video_id)

    def all(self) -> list[Job]:
        """Every job this process knows about, newest first."""
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.queued_at, reverse=True)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---- worker ------------------------------------------------------------

    def _set(self, job: Job, status: JobStatus, message: str, **fields) -> None:
        with self._lock:
            job.status = status
            job.message = message
            job.updated_at = time.time()
            for name, value in fields.items():
                setattr(job, name, value)

    def _run(self, job: Job, path: Path) -> None:
        """Probe + cut + embed + upsert. Never raises: every failure ends up on the job."""
        t0 = time.time()
        try:
            self._set(job, JobStatus.processing, "cutting the video into segments")
            processed = process_video(path, self.settings)
            self._set(
                job,
                JobStatus.indexing,
                f"embedding {len(processed.segments)} segments",
                title=processed.video.title,
                segments=len(processed.segments),
                duration=processed.video.duration,
            )

            points = segments_to_points(
                self.embedder,
                processed.segments,
                self.settings.vector_mode,
                root=self.settings.data_dir,
            )
            with self._write_lock:
                self.store.ensure_collection(self.embedder.dim)
                self.store.upsert(points)

            took = time.time() - t0
            self._set(
                job,
                JobStatus.done,
                f"{len(processed.segments)} segments indexed in {took:.1f} s",
            )
            if self.on_indexed is not None:
                self.on_indexed()
            log.info("indexed %s (%s) in %.1f s", job.filename, job.video_id, took)
        except IngestError as e:  # the file itself is unusable: show the reason, keep the file
            self._set(job, JobStatus.failed, "this file could not be read", error=str(e))
            log.warning("ingest failed for %s: %s", job.filename, e)
        except Exception as e:  # model or store problem
            self._set(job, JobStatus.failed, "processing failed", error=f"{type(e).__name__}: {e}")
            log.exception("ingest job failed for %s", job.filename)
