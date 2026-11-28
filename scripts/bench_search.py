"""C4: approximate (HNSW) vs exact search on a Qdrant server: latency and what HNSW loses.

    python scripts/bench_search.py            # all 2,990 MSR-VTT test captions

Uses SVS_QDRANT_URL / SVS_QDRANT_API_KEY (ignores SVS_QDRANT_PATH). Results go to
data/eval/bench_<collection>.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from svs.config import get_settings
from svs.embeddings import get_embedder
from svs.evaluate import dedupe_videos, load_queries, metrics_from_ranks, rank_of
from svs.store import QdrantStore


def wait_until_indexed(store: QdrantStore, timeout: float = 600) -> None:
    t0 = time.perf_counter()
    while True:
        info = store.client.get_collection(store.collection)
        done = f"{info.indexed_vectors_count}/{info.points_count}"
        print(f"  status {info.status.value}, HNSW-indexed {done}")
        if info.status.value == "green" or time.perf_counter() - t0 > timeout:
            return
        time.sleep(10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=int, default=None, help="Use only the first N queries")
    parser.add_argument("--depth", type=int, default=100, help="Points retrieved per query")
    args = parser.parse_args()

    s = get_settings().model_copy(update={"qdrant_path": None})
    captions = json.loads((s.data_dir / "raw/msrvtt/captions.json").read_text("utf-8"))
    queries = load_queries(captions, "test", 1)[: args.queries]
    qvecs = get_embedder(s).embed_text([q for q, _ in queries])

    store = QdrantStore.from_settings(s)
    print(f"server: {store.collection}, {store.count()} points")
    wait_until_indexed(store)
    store.search(qvecs[0], 1)  # warm the connection

    results = {}
    for mode in ["hnsw", "exact"]:
        lat, ranked, ids = [], [], []
        for v in qvecs:
            t0 = time.perf_counter()
            hits = store.search(v, args.depth, exact=(mode == "exact"))
            lat.append((time.perf_counter() - t0) * 1000)
            ids.append([h.id for h in hits])
            ranked.append(dedupe_videos([h.payload["video_id"] for h in hits]))
        m = metrics_from_ranks(
            [rank_of(vid, r) for (_, vid), r in zip(queries, ranked, strict=True)]
        )
        results[mode] = {
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "metrics": m.__dict__,
            "ids": ids,
        }
        p50, p95 = results[mode]["p50_ms"], results[mode]["p95_ms"]
        print(f"{mode:5s} p50 {p50:6.1f} ms  p95 {p95:6.1f} ms | {m.row()}")

    # ANN recall: how many of the true top-10 points HNSW also returned
    overlap = [
        len(set(a[:10]) & set(b[:10])) / 10
        for a, b in zip(results["hnsw"]["ids"], results["exact"]["ids"], strict=True)
    ]
    print(f"HNSW recall@10 vs exact: {np.mean(overlap) * 100:.2f}%")
    store.close()

    out = s.data_dir / "eval" / f"bench_{store.collection}.json"
    for r in results.values():
        r.pop("ids")
    results["ann_recall_at_10"] = float(np.mean(overlap))
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
