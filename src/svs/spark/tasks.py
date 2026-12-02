"""What runs inside Spark tasks: plain Python over an iterator of records, one partition at a time.

No pyspark import here, so these functions are tested directly (tests/test_spark_tasks.py).
Spark calls them through `mapPartitions` / `foreachPartition` (see svs.spark.jobs):

    map     video path        -> video record with its segments    (decode + frames, CPU)
    map     segment records   -> index points with vectors         (CLIP, batched)
    sink    index points      -> Qdrant upsert, one client per partition
    map     vectors block     -> per-query local top-K             (exact kNN, "map" side)
    reduce  top-K lists       -> global top-K per query            ("reduce" side)

Heavy objects (the CLIP model, a Qdrant client) are created once per partition, not per record:
that is why these are partition functions and not `map(lambda row: ...)`.
"""

from __future__ import annotations

import heapq
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence

import numpy as np

from svs.config import Settings

# One CLIP per Python worker process: Spark reuses workers between tasks
# (spark.python.worker.reuse), so the model is loaded once per process, not once per task.
_EMBEDDERS: dict[str, object] = {}

POINT_FIELDS = ("point_id", "segment_id", "video_id", "index", "start", "end", "thumbnail_path",
                "model", "frame_index", "frame_time")  # fmt: skip


def process_videos(paths: Iterable[str], settings: Settings, force: bool = False) -> Iterator[dict]:
    """Stage 1 (map): video file -> one record with the video's metadata and nested segments.

    Never raises: a broken file becomes a record with `ok=False` and the error, so one bad video
    can't fail the Spark job (Spark would retry the whole task, then abort the stage).
    """
    from svs.ingest.process import process_video
    from svs.manifest import load_processed
    from svs.schemas import make_video_id

    for path in paths:
        path = _local_path(path)
        t0 = time.perf_counter()
        record = {"source": path, "video_id": make_video_id(path), "ok": True, "error": None}
        try:
            done = None if force else load_processed(record["video_id"], settings)
            processed = done or process_video(path, settings)
        except Exception as e:  # noqa: BLE001 - every failure is data here
            yield {**record, **_empty_video(), "ok": False, "error": f"{type(e).__name__}: {e}",
                   "took_s": time.perf_counter() - t0}  # fmt: skip
            continue
        v = processed.video
        yield {
            **record,
            "path": v.path,
            "title": v.title,
            "duration": v.duration,
            "fps": v.fps,
            "width": v.width,
            "height": v.height,
            "reused": done is not None,
            "took_s": time.perf_counter() - t0,
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "index": s.index,
                    "start": s.start,
                    "end": s.end,
                    "frame_paths": list(s.frame_paths),
                    "frame_times": list(s.frame_times),
                    "thumbnail_path": s.thumbnail_path,
                }
                for s in processed.segments
            ],
        }


def _empty_video() -> dict:
    return {"path": None, "title": None, "duration": None, "fps": None, "width": None,
            "height": None, "reused": False, "segments": []}  # fmt: skip


def _local_path(path: str) -> str:
    """Spark file sources give URIs (file:/home/...); our code wants a local path."""
    if path.startswith("file:"):
        from urllib.parse import unquote, urlparse

        return unquote(urlparse(path).path)
    return path


def _embedder(settings: Settings):
    from svs.embeddings import get_embedder

    key = f"{settings.model_tag}@{settings.device}"
    if key not in _EMBEDDERS:
        _EMBEDDERS.clear()  # one model per worker: reused workers would pile models up in VRAM
        _free_gpu()
        _EMBEDDERS[key] = get_embedder(settings)
    return _EMBEDDERS[key]


def _free_gpu() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def embed_segments(
    rows: Iterable[dict], settings: Settings, batch: int = 256, embedder=None
) -> Iterator[dict]:
    """Stage 2 (map): segment records -> index points (one per segment, or per frame).

    Same math as `svs.index` (segments_to_points), in batches so the GPU gets full batches.
    """
    from svs.embeddings import segments_to_points
    from svs.schemas import Segment

    buffer: list[Segment] = []

    def flush() -> Iterator[dict]:
        emb = embedder or _embedder(settings)
        for p in segments_to_points(emb, buffer, settings.vector_mode, root=settings.data_dir):
            yield {
                "point_id": p.id,
                **{k: p.payload.get(k) for k in POINT_FIELDS[1:]},
                "vector": p.vector.astype(np.float32).tolist(),
            }
        buffer.clear()

    for row in rows:
        buffer.append(
            Segment(
                segment_id=row["segment_id"],
                video_id=row["video_id"],
                index=row["index"],
                start=row["start"],
                end=row["end"],
                frame_paths=list(row["frame_paths"]),
                frame_times=list(row["frame_times"]),
                thumbnail_path=row["thumbnail_path"],
            )
        )
        if len(buffer) >= batch:
            yield from flush()
    if buffer:
        yield from flush()


def to_index_points(rows: Iterable[dict]) -> list:
    from svs.embeddings import IndexPoint

    points = []
    for r in rows:
        payload = {k: r[k] for k in POINT_FIELDS[1:] if r.get(k) is not None}
        payload.setdefault("clip_path", None)
        points.append(IndexPoint(r["point_id"], np.asarray(r["vector"], np.float32), payload))
    return points


def upsert_partition(rows: Iterable[dict], settings: Settings, batch: int = 512) -> Iterator[int]:
    """Stage 3 (sink): write a partition's points to Qdrant with its own client.
    Partitions upsert in parallel; ids are deterministic, so a retried task overwrites."""
    from svs.store import QdrantStore

    store = QdrantStore.from_settings(settings)
    written = 0
    try:
        chunk: list[dict] = []
        for row in rows:
            chunk.append(row)
            if len(chunk) >= batch:
                store.upsert(to_index_points(chunk))
                written += len(chunk)
                chunk.clear()
        if chunk:
            store.upsert(to_index_points(chunk))
            written += len(chunk)
    finally:
        store.close()
    yield written


# ---- exact kNN as MapReduce --------------------------------------------------------------


def local_topk(
    rows: Iterable[dict], queries: np.ndarray, k: int, block: int = 4096
) -> Iterator[tuple[int, list[tuple[float, str]]]]:
    """Map side: this partition's best `k` points for every query, by dot product
    (= cosine, vectors are normalized). Vectors are scored in blocks: one matrix product per
    block instead of a Python loop per vector."""
    best: list[list[tuple[float, str]]] = [[] for _ in range(len(queries))]
    ids: list[str] = []
    vecs: list[Sequence[float]] = []

    def score_block() -> None:
        scores = np.asarray(vecs, dtype=np.float32) @ queries.T  # (block, n_queries)
        top = min(k, len(ids))
        for q in range(scores.shape[1]):
            col = scores[:, q]
            idx = np.argpartition(-col, top - 1)[:top]
            best[q] = merge_topk(best[q], [(float(col[i]), ids[i]) for i in idx], k)
        ids.clear()
        vecs.clear()

    for row in rows:
        ids.append(row["point_id"])
        vecs.append(row["vector"])
        if len(ids) >= block:
            score_block()
    if ids:
        score_block()
    for q, hits in enumerate(best):
        if hits:
            yield q, hits


def merge_topk(a: list[tuple[float, str]], b: list[tuple[float, str]], k: int):
    """Reduce side: two top-K lists -> one, best first. Associative and commutative, which is
    what lets Spark combine partial results in any order (and inside partitions first)."""
    return heapq.nlargest(k, a + b)


def recall_at_k(exact: Sequence[str], approx: Sequence[str]) -> float:
    """Share of the true top-K that the approximate search also returned."""
    return len(set(exact) & set(approx)) / len(exact) if exact else 1.0


def noisy_copies(
    rows: Iterable[dict], copies: int, noise: float = 0.05, seed: int = 0
) -> Iterator[dict]:
    """Scale-up for experiments: each vector + `copies` perturbed, re-normalized variants.
    Keeps the distribution of real data (clusters stay clusters) at any size."""
    rng = np.random.default_rng(seed)
    for row in rows:
        yield row
        v = np.asarray(row["vector"], np.float32)
        for c in range(copies):
            w = v + rng.normal(0, noise / np.sqrt(len(v)), len(v)).astype(np.float32)
            # a valid Qdrant id (UUID), stable across runs: the copies can be indexed too
            copy_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{row['point_id']}~{c}"))
            yield {**row, "point_id": copy_id, "vector": (w / np.linalg.norm(w)).tolist()}
