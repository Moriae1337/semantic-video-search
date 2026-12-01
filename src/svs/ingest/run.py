"""A3: process a folder of videos in parallel, survive broken files, skip finished work.

Usage: `python -m svs.ingest data/sample --workers 4`
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

from svs.config import Settings, get_settings
from svs.ingest.process import load_processed, process_video
from svs.schemas import make_video_id

log = logging.getLogger("svs.ingest")

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}
REPORT_FILE = "ingest_report.json"


@dataclass(frozen=True)
class FileResult:
    path: str
    ok: bool
    segments: int = 0
    video_seconds: float = 0.0
    took_s: float = 0.0
    error: str | None = None


@dataclass
class IngestReport:
    done: list[FileResult] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[FileResult] = field(default_factory=list)
    wall_s: float = 0.0
    workers: int = 1

    @property
    def video_seconds(self) -> float:
        return sum(r.video_seconds for r in self.done)

    def summary(self) -> str:
        speed = self.video_seconds / self.wall_s if self.wall_s else 0.0
        return (
            f"done {len(self.done)}, skipped {len(self.skipped)}, failed {len(self.failed)} | "
            f"{self.video_seconds / 3600:.2f} h of video in {self.wall_s:.1f} s "
            f"({speed:.1f}x realtime, {self.workers} workers)"
        )


def find_videos(folder: str | Path) -> list[Path]:
    """All video files under `folder`, recursively, in a stable order."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in VIDEO_EXTS)


def _process_one(path: Path, settings: Settings) -> FileResult:
    """Runs inside a worker process. Never raises: every error becomes a failed result."""
    t0 = time.perf_counter()
    try:
        res = process_video(path, settings)
    except Exception as e:  # one bad file must not stop the run
        return FileResult(str(path), ok=False, error=f"{type(e).__name__}: {e}")
    return FileResult(
        str(path),
        ok=True,
        segments=len(res.segments),
        video_seconds=res.video.duration,
        took_s=time.perf_counter() - t0,
    )


def ingest_folder(
    folder: str | Path,
    settings: Settings | None = None,
    workers: int | None = None,
    force: bool = False,
) -> IngestReport:
    """Process every video under `folder`. Re-running skips videos that have a manifest."""
    s = settings or get_settings()
    workers = workers or s.num_workers
    report = IngestReport(workers=workers)
    t0 = time.perf_counter()

    # video_id comes from the file name, so two files with the same name would collide
    paths = find_videos(folder)
    name_counts = Counter(p.name for p in paths)
    todo: list[Path] = []
    for p in paths:
        if name_counts[p.name] > 1:
            report.failed.append(FileResult(str(p), ok=False, error="duplicate file name"))
        elif not force and load_processed(make_video_id(p), s) is not None:
            report.skipped.append(str(p))
        else:
            todo.append(p)
    log.info("%d videos: %d to do, %d already done", len(paths), len(todo), len(report.skipped))

    finished = 0

    def collect(r: FileResult) -> None:
        nonlocal finished
        finished += 1
        (report.done if r.ok else report.failed).append(r)
        n, elapsed = finished, time.perf_counter() - t0
        eta = elapsed / n * (len(todo) - n) if n else 0.0
        status = f"{r.segments} segments, {r.took_s:.1f}s" if r.ok else f"FAILED {r.error}"
        log.info("[%d/%d] %s: %s | ETA %.0fs", n, len(todo), Path(r.path).name, status, eta)

    if workers == 1:  # in-process: easy to debug, and the baseline for the A4 benchmark
        for p in todo:
            collect(_process_one(p, s))
    else:
        # spawn, not fork: forking a process that already runs threads (FFmpeg's, Spark's py4j)
        # copies their locks in a locked state, and the child can hang in the decoder forever
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = {pool.submit(_process_one, p, s): p for p in todo}
            for fut in as_completed(futures):
                try:
                    collect(fut.result())
                except Exception as e:  # the worker process itself died (e.g. a crash in FFmpeg)
                    collect(FileResult(str(futures[fut]), ok=False, error=f"worker died: {e}"))

    report.wall_s = time.perf_counter() - t0
    _write_report(report, s)
    log.info(report.summary())
    return report


def _write_report(report: IngestReport, settings: Settings) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "summary": report.summary(),
        "failed": [asdict(r) for r in report.failed],
        "done": [asdict(r) for r in report.done],
        "skipped": report.skipped,
    }
    (settings.data_dir / REPORT_FILE).write_text(json.dumps(data, indent=1), encoding="utf-8")
