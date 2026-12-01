"""Spark jobs: the pipeline stages, SQL statistics, and exact kNN (MapReduce top-K)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DoubleType,
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from svs.config import Settings
from svs.spark import tasks
from svs.spark.session import lake_dir

log = logging.getLogger("svs.spark")

SEGMENT = StructType(
    [
        StructField("segment_id", StringType()),
        StructField("index", IntegerType()),
        StructField("start", DoubleType()),
        StructField("end", DoubleType()),
        StructField("frame_paths", ArrayType(StringType())),
        StructField("frame_times", ArrayType(DoubleType())),
        StructField("thumbnail_path", StringType()),
    ]
)
VIDEO = StructType(
    [
        StructField("source", StringType()),
        StructField("video_id", StringType()),
        StructField("ok", BooleanType()),
        StructField("error", StringType()),
        StructField("path", StringType()),
        StructField("title", StringType()),
        StructField("duration", DoubleType()),
        StructField("fps", DoubleType()),
        StructField("width", IntegerType()),
        StructField("height", IntegerType()),
        StructField("reused", BooleanType()),
        StructField("took_s", DoubleType()),
        StructField("segments", ArrayType(SEGMENT)),
    ]
)
POINT = StructType(
    [
        StructField("point_id", StringType()),
        StructField("segment_id", StringType()),
        StructField("video_id", StringType()),
        StructField("index", IntegerType()),
        StructField("start", DoubleType()),
        StructField("end", DoubleType()),
        StructField("thumbnail_path", StringType()),
        StructField("model", StringType()),
        StructField("frame_index", IntegerType()),
        StructField("frame_time", DoubleType()),
        StructField("vector", ArrayType(FloatType())),
    ]
)


def _as_dicts(df: DataFrame):
    return df.rdd.map(lambda row: row.asDict(recursive=True))


# ---- stage 1: videos -> segments ------------------------------------------------------------


def segments_job(
    spark: SparkSession,
    paths: list[str],
    settings: Settings,
    force: bool = False,
    partitions: int | None = None,
) -> DataFrame:
    """One record per video, segments nested. Lazy: runs when the result is written.

    Default: ~8 tasks per core. Spark hands tasks to free cores as they finish, so a core that
    got long videos doesn't keep the others waiting (dynamic load balancing); fewer, bigger
    tasks than one per video, because each task costs ~70 ms of scheduling (measured).
    """
    per_core = 8 * spark.sparkContext.defaultParallelism
    n = max(1, min(partitions or per_core, len(paths)))
    rdd = spark.sparkContext.parallelize(paths, n).mapPartitions(
        lambda it: tasks.process_videos(it, settings, force)
    )
    return spark.createDataFrame(rdd, VIDEO)


def segments_of(videos: DataFrame) -> DataFrame:
    """Flat segments table: explode the nested array (one row per segment)."""
    return (
        videos.where("ok")
        .select("video_id", F.explode("segments").alias("s"))
        .select("video_id", "s.*")
    )


# ---- stage 2: segments -> vectors -----------------------------------------------------------


def embed_job(
    spark: SparkSession,
    videos: DataFrame,
    settings: Settings,
    partitions: int = 2,
    make_embedder=None,
) -> DataFrame:
    """CLIP over all segments. `partitions` = how many models run at once: on one GPU 1-2
    (each holds a copy of the model), on CPUs one per core. `make_embedder`: a picklable
    factory run in the workers instead of CLIP (tests)."""
    segments = segments_of(videos).repartition(partitions)

    def embed(rows):
        emb = make_embedder() if make_embedder else None
        return tasks.embed_segments(rows, settings, embedder=emb)

    rdd = _as_dicts(segments).mapPartitions(embed)
    return spark.createDataFrame(rdd, POINT)


# ---- stage 3: vectors -> Qdrant -------------------------------------------------------------


def load_job(vectors: DataFrame, settings: Settings) -> int:
    """Upsert every point. A Qdrant server takes writes from all partitions at once; the
    embedded local mode is one process holding a file lock, so then the driver writes alone."""
    from svs.store import QdrantStore

    first = vectors.select("vector").first()
    if first is None:
        return 0
    store = QdrantStore.from_settings(settings)
    try:
        store.ensure_collection(len(first.vector))
        if settings.qdrant_path is None:
            store.close()
            return int(
                _as_dicts(vectors)
                .mapPartitions(lambda it: tasks.upsert_partition(it, settings))
                .sum()
            )
        written, chunk = 0, []
        for row in vectors.toLocalIterator():
            chunk.append(row.asDict())
            if len(chunk) >= 1024:
                store.upsert(tasks.to_index_points(chunk))
                written, chunk = written + len(chunk), []
        if chunk:
            store.upsert(tasks.to_index_points(chunk))
            written += len(chunk)
        return written
    finally:
        store.close()


# ---- the whole pipeline ---------------------------------------------------------------------


def run_pipeline(
    spark: SparkSession,
    paths: list[str],
    settings: Settings,
    embed_partitions: int = 2,
    force: bool = False,
    load: bool = True,
    make_embedder=None,
) -> dict:
    """Stages run one after the other, each writing Parquet that the next one reads: a stage
    can be re-run alone (e.g. a new model re-embeds without decoding video again)."""
    lake = lake_dir(settings)
    report: dict = {"videos_in": len(paths), "cores": spark.sparkContext.defaultParallelism}

    t0 = time.perf_counter()
    segments_job(spark, paths, settings, force).write.mode("overwrite").parquet(
        str(lake / "videos")
    )
    videos = spark.read.parquet(str(lake / "videos"))
    report["stage1_segments_s"] = time.perf_counter() - t0
    row = videos.agg(
        F.sum(F.col("ok").cast("int")).alias("ok"),
        F.sum((~F.col("ok")).cast("int")).alias("failed"),
        F.sum("duration").alias("seconds"),
        F.sum(F.size("segments")).alias("segments"),
    ).first()
    report.update(videos_ok=row.ok, videos_failed=row.failed, video_hours=(row.seconds or 0) / 3600,
                  segments=row.segments)  # fmt: skip
    log.info("stage 1: %s", report)

    t0 = time.perf_counter()
    points = embed_job(spark, videos, settings, embed_partitions, make_embedder)
    points.write.mode("overwrite").parquet(str(lake / "vectors"))
    vectors = spark.read.parquet(str(lake / "vectors"))
    report["stage2_embed_s"] = time.perf_counter() - t0
    report["points"] = vectors.count()
    log.info("stage 2: %d points in %.1f s", report["points"], report["stage2_embed_s"])

    if load:
        t0 = time.perf_counter()
        report["points_written"] = load_job(vectors, settings)
        report["stage3_load_s"] = time.perf_counter() - t0
        log.info("stage 3: %d points in %.1f s", report["points_written"], report["stage3_load_s"])

    _write_json(lake / "run_report.json", report)
    return report


# ---- Spark SQL over the lake ----------------------------------------------------------------


def register_views(spark: SparkSession, settings: Settings) -> list[str]:
    """videos, segments, vectors (Parquet) and captions (MSR-VTT annotations) as SQL tables."""
    lake, views = lake_dir(settings), []
    if (lake / "videos").exists():
        videos = spark.read.parquet(str(lake / "videos"))
        videos.createOrReplaceTempView("videos")
        segments_of(videos).createOrReplaceTempView("segments")
        views += ["videos", "segments"]
    if (lake / "vectors").exists():
        spark.read.parquet(str(lake / "vectors")).createOrReplaceTempView("vectors")
        views.append("vectors")
    captions = settings.data_dir / "raw" / "msrvtt" / "captions.json"
    if captions.exists():
        data = json.loads(captions.read_text("utf-8"))
        rows = [(name, v["split"], int(v["category"]), len(v["captions"]))
                for name, v in data.items()]  # fmt: skip
        spark.createDataFrame(rows, "title string, split string, category int, n_captions int") \
            .createOrReplaceTempView("captions")  # fmt: skip
        views.append("captions")
    return views


STATS_SQL = {
    "overview": """
        SELECT count(*) AS videos, sum(CAST(ok AS INT)) AS ok, sum(CAST(NOT ok AS INT)) AS failed,
               round(sum(duration) / 3600, 2) AS hours, sum(size(segments)) AS segments,
               round(avg(size(segments)), 1) AS segments_per_video,
               round(sum(took_s) / sum(duration), 4) AS cpu_s_per_video_s
        FROM videos""",
    "duration_buckets": """
        SELECT CAST(floor(duration / 10) * 10 AS INT) AS from_s, count(*) AS videos
        FROM videos WHERE ok GROUP BY 1 ORDER BY 1""",
    "resolutions": """
        SELECT concat(width, 'x', height) AS size, count(*) AS videos
        FROM videos WHERE ok GROUP BY 1 ORDER BY videos DESC LIMIT 8""",
    "frames": """
        SELECT sum(size(frame_paths)) AS frames, round(avg(end - start), 2) AS avg_segment_s
        FROM segments""",
    "by_category": """
        SELECT c.category, count(*) AS videos, round(sum(v.duration) / 3600, 2) AS hours,
               sum(size(v.segments)) AS segments
        FROM videos v JOIN captions c ON v.title = c.title
        WHERE v.ok GROUP BY c.category ORDER BY videos DESC""",
    "by_split": """
        SELECT c.split, count(*) AS videos, sum(size(v.segments)) AS segments
        FROM videos v JOIN captions c ON v.title = c.title WHERE v.ok GROUP BY c.split""",
    "points_per_model": "SELECT model, count(*) AS points FROM vectors GROUP BY model",
}
NEEDS = {"by_category": {"captions"}, "by_split": {"captions"}, "points_per_model": {"vectors"},
         "frames": {"segments"}}  # fmt: skip


def stats_job(spark: SparkSession, settings: Settings) -> dict:
    views = set(register_views(spark, settings))
    out = {}
    for name, sql in STATS_SQL.items():
        if "videos" not in views or not NEEDS.get(name, set()) <= views:
            continue
        out[name] = [r.asDict() for r in spark.sql(sql).collect()]
    _write_json(lake_dir(settings) / "stats.json", out)
    return out


# ---- exact kNN: map (local top-K) + reduce (merge) --------------------------------------------


def exact_knn(
    spark: SparkSession, vectors: DataFrame, queries: np.ndarray, k: int
) -> dict[int, list[tuple[float, str]]]:
    """True top-K of every query over all vectors, computed as MapReduce:

        map:     each partition scores its vectors against all queries -> (query, local top-K)
        combine: reduceByKey merges inside a partition before the shuffle (fewer bytes moved)
        reduce:  partial lists of one query -> its global top-K

    The shuffle moves only n_partitions x n_queries x K pairs, never the vectors.
    """
    bq = spark.sparkContext.broadcast(np.ascontiguousarray(queries, dtype=np.float32))
    pairs = (
        _as_dicts(vectors.select("point_id", "vector"))
        .mapPartitions(lambda it: tasks.local_topk(it, bq.value, k))
        .reduceByKey(lambda a, b: tasks.merge_topk(a, b, k))
    )
    return dict(pairs.collect())


def knn_job(
    spark: SparkSession,
    settings: Settings,
    n_queries: int = 200,
    k: int = 10,
    copies: int = 0,
    compare_ann: bool = True,
) -> dict:
    """Exact top-K on Spark as ground truth, against Qdrant's HNSW on the same queries.
    `copies`: grow the gallery with perturbed copies of each vector (scale experiment)."""
    from svs.embeddings import get_embedder
    from svs.evaluate import load_queries

    lake = lake_dir(settings)
    vectors = spark.read.parquet(str(lake / "vectors")).select("point_id", "vector")
    if copies:
        vectors = spark.createDataFrame(
            _as_dicts(vectors).mapPartitions(lambda it: tasks.noisy_copies(it, copies)),
            "point_id string, vector array<float>",
        )
    vectors = vectors.cache()
    n_vectors = vectors.count()  # materializes the cache: the timing below is the search only

    captions = json.loads((settings.data_dir / "raw/msrvtt/captions.json").read_text("utf-8"))
    texts = [c for c, _ in load_queries(captions, "test", 1)][:n_queries]
    q = get_embedder(settings).embed_text(texts).astype(np.float32)

    t0 = time.perf_counter()
    exact = exact_knn(spark, vectors, q, k)
    spark_s = time.perf_counter() - t0
    report = {"vectors": n_vectors, "queries": len(texts), "k": k, "copies": copies,
              "cores": spark.sparkContext.defaultParallelism,
              "partitions": vectors.rdd.getNumPartitions(), "spark_exact_s": round(spark_s, 2),
              "spark_exact_ms_per_query": round(spark_s / len(texts) * 1000, 2)}  # fmt: skip

    if compare_ann and not copies:  # Qdrant holds the real vectors only
        from svs.store import QdrantStore

        store = QdrantStore.from_settings(settings)
        try:
            recalls, t0 = [], time.perf_counter()
            for i, vec in enumerate(q):
                ann = [h.id for h in store.search(vec, k)]
                recalls.append(tasks.recall_at_k([pid for _, pid in exact.get(i, [])], ann))
            report["ann_ms_per_query"] = round((time.perf_counter() - t0) / len(q) * 1000, 2)
            report["ann_recall_at_k"] = round(float(np.mean(recalls)), 4)
        finally:
            store.close()
    vectors.unpersist()
    _write_json(lake / f"knn_report_c{copies}.json", report)
    return report


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
