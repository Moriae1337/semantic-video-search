"""Benchmarks that run on the lake: search vs index size (C4) and model comparison (B4).

    python -m svs.spark scale --copies 0 3 9 30     # needs a Qdrant server (SVS_QDRANT_URL)
    python -m svs.spark models ViT-B-32/laion2b_s34b_b79k ViT-L-14/laion2b_s32b_b82k

Both read what `run` left in the lake, so neither decodes a single video again: `scale` grows
lake/vectors with perturbed copies and loads it into Qdrant from all partitions at once;
`models` re-runs only the GPU stage on lake/videos with another model.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
from pyspark.sql import DataFrame, SparkSession

from svs.config import Settings
from svs.spark import jobs, tasks
from svs.spark.session import lake_dir

log = logging.getLogger(__name__)

SCALE_COLLECTION = "svs_bench_scale"


def percentiles(seconds: list[float]) -> dict:
    """p50 / p95 / mean of a list of durations, in milliseconds."""
    ms = np.asarray(seconds, dtype=np.float64) * 1000
    return {"p50_ms": round(float(np.percentile(ms, 50)), 2),
            "p95_ms": round(float(np.percentile(ms, 95)), 2),
            "mean_ms": round(float(ms.mean()), 2)}  # fmt: skip


def _test_queries(settings: Settings, n: int | None = None) -> list[tuple[str, str]]:
    from svs.evaluate import load_queries

    captions = json.loads((settings.data_dir / "raw/msrvtt/captions.json").read_text("utf-8"))
    queries = load_queries(captions, "test", 1)
    return queries[:n] if n else queries


# ---- C4: search latency against index size ---------------------------------------------------


def upsert_raw(rows, url: str, collection: str, batch: int = 1024):
    """Partition -> Qdrant server, vectors only (no payload): the benchmark measures the index."""
    from qdrant_client import QdrantClient, models

    client = QdrantClient(url=url, timeout=300)
    written, ids, vecs = 0, [], []
    try:
        for row in rows:
            ids.append(row["point_id"])
            vecs.append(row["vector"])
            if len(ids) >= batch:
                client.upsert(collection, models.Batch(ids=ids, vectors=vecs), wait=True)
                written, ids, vecs = written + len(ids), [], []
        if ids:
            client.upsert(collection, models.Batch(ids=ids, vectors=vecs), wait=True)
            written += len(ids)
    finally:
        client.close()
    yield written


def _create_collection(client, dim: int) -> None:
    from qdrant_client import models

    if client.collection_exists(SCALE_COLLECTION):
        client.delete_collection(SCALE_COLLECTION)
    client.create_collection(
        SCALE_COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        # int8 copy of every vector kept in RAM next to the float32 one: the same collection
        # answers both ways (SearchParams.quantization.ignore), so both see the same graph.
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=0.99, always_ram=True
            )
        ),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),  # bulk load first
    )


def _wait_indexed(client, points: int, timeout: float = 3600) -> float:
    """Turn indexing on and wait until every vector is in the HNSW graph."""
    from qdrant_client import models

    t0 = time.perf_counter()
    client.update_collection(
        SCALE_COLLECTION, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1)
    )
    while time.perf_counter() - t0 < timeout:
        info = client.get_collection(SCALE_COLLECTION)
        done = (info.indexed_vectors_count or 0) >= points
        if info.status == models.CollectionStatus.GREEN and done:
            return time.perf_counter() - t0
        time.sleep(2)
    raise TimeoutError(f"HNSW not built after {timeout} s")


def _search_modes(ef: list[int]):
    from qdrant_client import models

    no_q = models.QuantizationSearchParams(ignore=True)
    int8 = models.QuantizationSearchParams(ignore=False, rescore=True, oversampling=2.0)
    yield "exact", models.SearchParams(exact=True, quantization=no_q)
    for e in ef:
        yield f"hnsw_ef{e}", models.SearchParams(hnsw_ef=e, quantization=no_q)
    for e in ef:
        yield f"int8_ef{e}", models.SearchParams(hnsw_ef=e, quantization=int8)


def _measure(client, q: np.ndarray, k: int, params) -> tuple[list[list], list[float]]:
    hits, took = [], []
    for v in q[:20]:  # warm-up: caches, first-touch page faults
        client.query_points(SCALE_COLLECTION, query=v.tolist(), limit=k, search_params=params)
    for v in q:
        t0 = time.perf_counter()
        res = client.query_points(SCALE_COLLECTION, query=v.tolist(), limit=k, search_params=params)
        took.append(time.perf_counter() - t0)
        hits.append([str(p.id) for p in res.points])
    return hits, took


def scale_job(
    spark: SparkSession,
    settings: Settings,
    copies: list[int],
    n_queries: int = 300,
    k: int = 10,
    ef: list[int] | None = None,
    partitions: int = 16,
) -> dict:
    """For each gallery size: load it into Qdrant from all partitions, build HNSW, then time
    exact / HNSW / HNSW + int8 search one query at a time, with recall against exact."""
    from qdrant_client import QdrantClient

    from svs.embeddings import get_embedder

    if not settings.qdrant_url:
        raise SystemExit("scale needs a Qdrant server: set SVS_QDRANT_URL")
    ef = ef or [16, 32, 64, 128]
    lake = lake_dir(settings)
    base = spark.read.parquet(str(lake / "vectors")).select("point_id", "vector")
    dim = len(base.first().vector)

    texts = [t for t, _ in _test_queries(settings, n_queries)]
    emb = get_embedder(settings)
    emb.embed_text(texts[:4])  # warm-up
    embed_s = []
    for t in texts:  # one at a time, like the API
        t0 = time.perf_counter()
        emb.embed_text([t])
        embed_s.append(time.perf_counter() - t0)
    q = emb.embed_text(texts).astype(np.float32)

    url = settings.qdrant_url
    client = QdrantClient(url=url, timeout=300)
    report: dict = {"queries": len(texts), "k": k, "dim": dim,
                    "hnsw": {"m": 16, "ef_construct": 100},
                    "device": str(getattr(emb, "device", "")),
                    "query_embedding": percentiles(embed_s), "sizes": []}  # fmt: skip
    try:
        for c in copies:
            gallery: DataFrame = base
            if c:
                gallery = spark.createDataFrame(
                    jobs._as_dicts(base).mapPartitions(lambda it, c=c: tasks.noisy_copies(it, c)),
                    "point_id string, vector array<float>",
                )
            gallery = gallery.repartition(partitions)
            _create_collection(client, dim)
            t0 = time.perf_counter()
            n = int(
                jobs._as_dicts(gallery)
                .mapPartitions(lambda it: upsert_raw(it, url, SCALE_COLLECTION))
                .sum()
            )
            upload_s = time.perf_counter() - t0
            index_s = _wait_indexed(client, n)
            log.info("%d vectors: upload %.0f s, HNSW %.0f s", n, upload_s, index_s)

            size = {"copies": c, "vectors": n, "upload_s": round(upload_s, 1),
                    "upload_per_s": round(n / upload_s), "index_s": round(index_s, 1),
                    "float32_mb": round(n * dim * 4 / 2**20), "int8_mb": round(n * dim / 2**20),
                    "modes": {}}  # fmt: skip
            truth = None
            for name, params in _search_modes(ef):
                hits, took = _measure(client, q, k, params)
                truth = truth or hits  # exact runs first
                pairs = zip(truth, hits, strict=True)
                recall = np.mean([tasks.recall_at_k(t, h) for t, h in pairs])
                size["modes"][name] = {**percentiles(took), "recall": round(float(recall), 4)}
                log.info("  %-10s %s", name, size["modes"][name])
            report["sizes"].append(size)
            jobs._write_json(lake / "search_scale.json", report)  # partial results survive
    finally:
        client.close()
    return report


# ---- B4: model comparison ---------------------------------------------------------------------


def evaluate_vectors(
    video_ids: list[str], vectors: np.ndarray, query_vectors: np.ndarray, targets: list[str]
):
    """Recall@K over the test gallery, exact search: the same protocol as `svs.evaluate`."""
    from svs.evaluate import exact_ranker, metrics_from_ranks, rank_of

    rank = exact_ranker([{"video_id": v} for v in video_ids], vectors, set(targets))
    ranked = []
    for i in range(0, len(query_vectors), 256):
        ranked += rank(query_vectors[i : i + 256])
    return metrics_from_ranks([rank_of(t, r) for t, r in zip(targets, ranked, strict=True)])


def models_job(
    spark: SparkSession, settings: Settings, models_: list[str], partitions: int = 2
) -> dict:
    """For each `name/pretrained`: GPU stage over lake/videos -> lake/vectors_<model>, then
    R@K on the MSR-VTT test split, index speed, query speed and memory."""
    from svs.embeddings import get_embedder

    lake = lake_dir(settings)
    videos = spark.read.parquet(str(lake / "videos"))
    frames = jobs.segments_of(videos).selectExpr("sum(size(frame_paths))").first()[0]
    queries = _test_queries(settings)
    texts, targets = [t for t, _ in queries], [v for _, v in queries]
    out = lake / "models.json"
    report = json.loads(out.read_text("utf-8")) if out.exists() else {}
    for tag in models_:
        name, pretrained = tag.split("/", 1)
        s = settings.model_copy(update={"model_name": name, "model_pretrained": pretrained})
        slug = s.collection_name
        t0 = time.perf_counter()
        jobs.embed_job(spark, videos, s, partitions).write.mode("overwrite").parquet(
            str(lake / f"vectors__{slug}")
        )
        embed_s = time.perf_counter() - t0
        rows = spark.read.parquet(str(lake / f"vectors__{slug}")).select("video_id", "vector")
        rows = rows.collect()  # ~30k x dim floats: fits the driver
        video_ids = [r.video_id for r in rows]
        vectors = np.asarray([r.vector for r in rows], dtype=np.float32)

        emb = get_embedder(s)
        emb.embed_text(texts[:4])
        one = []
        for t in texts[:200]:
            t1 = time.perf_counter()
            emb.embed_text([t])
            one.append(time.perf_counter() - t1)
        qv = emb.embed_text(texts).astype(np.float32)
        m = evaluate_vectors(video_ids, vectors, qv, targets)
        params = sum(p.numel() for p in emb.model.parameters()) if hasattr(emb, "model") else None
        report[tag] = {
            "model": tag, "dim": int(vectors.shape[1]), "points": len(vectors),
            "params_m": round(params / 1e6) if params else None,
            "r1": round(m.r1, 1), "r5": round(m.r5, 1), "r10": round(m.r10, 1),
            "medr": m.medr, "mrr": round(m.mrr, 3), "queries": m.queries,
            "embed_s": round(embed_s, 1), "frames_per_s": round(frames / embed_s),
            "query_ms": percentiles(one), "index_mb": round(vectors.nbytes / 2**20, 1),
        }  # fmt: skip
        log.info("%s: %s", tag, report[tag])
        del emb
        tasks._EMBEDDERS.clear()
        tasks._free_gpu()
        jobs._write_json(out, report)
    return report
