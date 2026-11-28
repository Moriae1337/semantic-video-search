"""B3 (first version): segments from zone A -> CLIP vectors (B) -> vector store (C).

Usage: `python -m svs.index` indexes every video that zone A finished (has a manifest).
Re-running is safe: point ids are deterministic, so upsert overwrites instead of duplicating.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass

from svs.config import Settings, get_settings
from svs.embeddings import Embedder, get_embedder, segments_to_points
from svs.ingest.process import FRAMES_SUBDIR, MANIFEST, load_processed
from svs.schemas import Segment
from svs.store import QdrantStore, VectorStore

log = logging.getLogger("svs.index")


@dataclass(frozen=True)
class IndexStats:
    videos: int
    segments: int
    frames: int
    points: int
    seconds: float

    def summary(self) -> str:
        fps = self.frames / self.seconds if self.seconds else 0.0
        return (
            f"{self.videos} videos, {self.segments} segments, {self.points} points "
            f"in {self.seconds:.1f} s ({fps:.0f} frames/s)"
        )


def processed_video_ids(settings: Settings) -> list[str]:
    """Videos that zone A finished: the ones with a manifest."""
    return sorted(p.parent.name for p in (settings.data_dir / FRAMES_SUBDIR).glob(f"*/{MANIFEST}"))


def index_videos(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    limit: int | None = None,
    chunk_segments: int = 512,
) -> IndexStats:
    """Embed all processed videos and write them to the store, `chunk_segments` at a time.

    Chunks keep memory flat on big datasets and let the GPU work on full batches.
    """
    s = settings or get_settings()
    embedder = embedder or get_embedder(s)
    store = store or QdrantStore.from_settings(s)
    store.ensure_collection(embedder.dim)

    ids = processed_video_ids(s)[:limit]
    t0 = time.perf_counter()
    buffer: list[Segment] = []
    n_segments = n_frames = n_points = 0

    def flush() -> None:
        nonlocal n_points
        if buffer:
            points = segments_to_points(embedder, buffer, s.vector_mode, root=s.data_dir)
            store.upsert(points)
            n_points += len(points)
            buffer.clear()

    for i, video_id in enumerate(ids, 1):
        processed = load_processed(video_id, s)
        if processed is None:  # manifest removed in the meantime
            continue
        buffer.extend(processed.segments)
        n_segments += len(processed.segments)
        n_frames += sum(len(seg.frame_paths) for seg in processed.segments)
        if len(buffer) >= chunk_segments:
            flush()
            rate = n_frames / (time.perf_counter() - t0)
            log.info("[%d/%d videos] %d points, %.0f frames/s", i, len(ids), n_points, rate)
    flush()

    stats = IndexStats(len(ids), n_segments, n_frames, n_points, time.perf_counter() - t0)
    log.info(stats.summary())
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index processed videos into the vector store.")
    parser.add_argument("--limit", type=int, help="Index only the first N videos")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    s = get_settings()
    log.info("model %s on %s -> collection %s", s.model_tag, s.device, s.collection_name)
    store = QdrantStore.from_settings(s)
    try:
        index_videos(s, store=store, limit=args.limit)
    finally:
        store.close()


if __name__ == "__main__":
    main()
