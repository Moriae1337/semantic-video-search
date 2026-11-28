"""B4: text-to-video retrieval quality on MSR-VTT captions.

Query = a human caption of a test clip; the correct answer = that clip. A clip's score is the
best score of any of its segments (or frames), so "the right moment anywhere in the clip" counts.

Two galleries:
  all   every indexed clip (10k), through the real search path (`Searcher`)  -> what users get
  test  only the 2,990 test clips, exact search in numpy                     -> comparable to papers

Usage: `python -m svs.evaluate --gallery test --captions 1`
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from svs.config import Settings, get_settings
from svs.schemas import make_video_id

log = logging.getLogger("svs.evaluate")

# Ranks are 1-based. A clip that is not in the retrieved list gets rank = MISS.
MISS = 10**9


@dataclass(frozen=True)
class Metrics:
    queries: int
    r1: float
    r5: float
    r10: float
    medr: float
    mrr: float

    def row(self) -> str:
        return (
            f"R@1 {self.r1:5.1f} | R@5 {self.r5:5.1f} | R@10 {self.r10:5.1f} | "
            f"MedR {self.medr:5.0f} | MRR {self.mrr:.3f} | n={self.queries}"
        )


def metrics_from_ranks(ranks: Sequence[int]) -> Metrics:
    """Recall@K in %, median rank, mean reciprocal rank. MISS counts as 'not found'."""
    r = np.asarray(ranks, dtype=np.float64)
    return Metrics(
        queries=len(r),
        r1=float((r <= 1).mean() * 100),
        r5=float((r <= 5).mean() * 100),
        r10=float((r <= 10).mean() * 100),
        medr=float(np.median(r)),
        mrr=float(np.where(r < MISS, 1.0 / r, 0.0).mean()),
    )


def rank_of(target: str, ranked_videos: Sequence[str]) -> int:
    try:
        return ranked_videos.index(target) + 1
    except ValueError:
        return MISS


def dedupe_videos(video_ids: Sequence[str]) -> list[str]:
    """Hits are sorted by score; a video's first hit is its best, so keep first occurrences."""
    return list(dict.fromkeys(video_ids))


def load_queries(captions: dict, split: str = "test", per_video: int = 1) -> list[tuple[str, str]]:
    """(caption, video_id) pairs: the first `per_video` captions of every clip in `split`."""
    out = []
    for name, info in captions.items():
        if info["split"] == split:
            vid = make_video_id(f"{name}.mp4")
            out += [(c, vid) for c in info["captions"][:per_video]]
    return out


def exact_ranker(
    payloads: list[dict], vectors: np.ndarray, gallery: set[str]
) -> Callable[[np.ndarray], list[list[str]]]:
    """Exact search over all points of the gallery: one matrix multiply per batch of queries."""
    keep = [i for i, p in enumerate(payloads) if p["video_id"] in gallery]
    point_videos = np.array([payloads[i]["video_id"] for i in keep])
    matrix = vectors[keep]

    def rank(query_vectors: np.ndarray) -> list[list[str]]:
        scores = query_vectors @ matrix.T  # cosine, since all vectors are normalized
        order = np.argsort(-scores, axis=1)
        return [dedupe_videos(point_videos[row].tolist()) for row in order]

    return rank


def evaluate(
    settings: Settings,
    gallery: str = "test",
    per_video: int = 1,
    depth: int = 200,
) -> tuple[Metrics, list[dict]]:
    """Run all queries and return metrics plus per-query details (for good/bad examples)."""
    from svs.search import Searcher

    captions_file = settings.data_dir / "raw" / "msrvtt" / "captions.json"
    captions = json.loads(captions_file.read_text("utf-8"))
    queries = load_queries(captions, "test", per_video)
    log.info(
        "%d queries, gallery=%s, collection=%s", len(queries), gallery, settings.collection_name
    )

    with Searcher(settings) as searcher:
        t0 = time.perf_counter()
        qvecs = searcher.embedder.embed_text([q for q, _ in queries])
        log.info("embedded queries in %.1f s", time.perf_counter() - t0)

        t0 = time.perf_counter()
        if gallery == "test":
            test_ids = {vid for _, vid in queries}
            payloads, vectors = searcher.store.all_points()
            rank = exact_ranker(payloads, vectors, test_ids)
            ranked = []
            for i in range(0, len(qvecs), 256):
                ranked += rank(qvecs[i : i + 256])
        else:  # real search path, whole index
            ranked = [
                dedupe_videos([h.video_id for h in searcher.search_vector(v, depth)]) for v in qvecs
            ]
        took = time.perf_counter() - t0

    ranks = [rank_of(vid, r) for (_, vid), r in zip(queries, ranked, strict=True)]
    metrics = metrics_from_ranks(ranks)
    log.info("searched in %.1f s (%.1f ms/query)", took, took / len(queries) * 1000)
    details = [
        {"query": q, "video_id": vid, "rank": rk, "top": r[:5]}
        for (q, vid), rk, r in zip(queries, ranks, ranked, strict=True)
    ]
    return metrics, details


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Recall@K on MSR-VTT test captions.")
    parser.add_argument("--gallery", choices=["test", "all"], default="test")
    parser.add_argument("--captions", type=int, default=1, help="Captions per clip used as queries")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    s = get_settings()
    metrics, details = evaluate(s, args.gallery, args.captions)
    out = s.data_dir / "eval" / f"{s.collection_name}__{args.gallery}__c{args.captions}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"metrics": asdict(metrics), "details": details}, indent=1), encoding="utf-8"
    )
    print(f"\n{s.model_tag} | {s.vector_mode.value} | gallery={args.gallery}")
    print(metrics.row())
    print(f"details: {out}")


if __name__ == "__main__":
    main()
