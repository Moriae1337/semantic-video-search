"""Text query -> best segments. Used by the CLI now, and by the API (C3) and evaluation (B4) later.

Usage: `python -m svs.search "a man writing on a whiteboard" -k 5`
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np

from svs.config import Settings, get_settings
from svs.embeddings import Embedder, get_embedder
from svs.schemas import VectorMode
from svs.store import Hit, QdrantStore, VectorStore


@dataclass(frozen=True)
class SegmentHit:
    segment_id: str
    video_id: str
    start: float
    end: float
    score: float
    thumbnail_path: str
    matched_frame_time: float | None = None


class Searcher:
    """Holds the model and the store, so they are loaded once and reused for every query."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self.store = store or QdrantStore.from_settings(self.settings)

    def search(self, query: str, k: int = 10, video_id: str | None = None) -> list[SegmentHit]:
        return self.search_vector(self.embedder.embed_text([query])[0], k, video_id)

    def search_vector(
        self, vector: np.ndarray, k: int = 10, video_id: str | None = None
    ) -> list[SegmentHit]:
        """Search with an already embedded query (lets evaluation embed queries in batches)."""
        if self.settings.vector_mode == VectorMode.segment:
            return [_to_segment_hit(h) for h in self.store.search(vector, k, video_id)]

        # frame mode: several points per segment. Over-fetch, keep each segment's best frame.
        hits = self.store.search(vector, k * self.settings.frames_per_segment, video_id)
        best: dict[str, SegmentHit] = {}
        for h in hits:  # already sorted by score, so the first hit per segment is its best
            sid = h.payload["segment_id"]
            if sid not in best:
                best[sid] = _to_segment_hit(h, h.payload.get("frame_time"))
        return list(best.values())[:k]

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Searcher:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _to_segment_hit(h: Hit, frame_time: float | None = None) -> SegmentHit:
    p = h.payload
    return SegmentHit(
        segment_id=p["segment_id"],
        video_id=p["video_id"],
        start=p["start"],
        end=p["end"],
        score=h.score,
        thumbnail_path=p["thumbnail_path"],
        matched_frame_time=frame_time,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search indexed videos with a text query.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    s = get_settings()
    from svs.ingest.process import load_processed

    # dataset captions, if present, to eyeball whether a hit is right
    captions_file = s.data_dir / "raw" / "msrvtt" / "captions.json"
    captions = json.loads(captions_file.read_text("utf-8")) if captions_file.exists() else {}

    with Searcher(s) as searcher:
        t0 = time.perf_counter()
        hits = searcher.search(args.query, args.k)
        took = (time.perf_counter() - t0) * 1000

    print(f'"{args.query}"  ({took:.0f} ms, {s.model_tag})\n')
    for rank, h in enumerate(hits, 1):
        processed = load_processed(h.video_id, s)
        name = processed.video.title if processed else h.video_id
        caption = (captions.get(name) or {}).get("captions", ["-"])[0]
        print(f"{rank}. {h.score:.3f}  {name}  {h.start:5.1f}-{h.end:5.1f}s  | {caption}")


if __name__ == "__main__":
    main()
