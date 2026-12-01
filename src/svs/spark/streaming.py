"""Structured Streaming: videos dropped into a folder are indexed within seconds, no restart.

    python -m svs.spark stream data/inbox          # then copy .mp4 files into data/inbox

Spark watches the folder as an unbounded table of files. Every trigger (micro-batch) gets
only the files that appeared since the last one; the checkpoint remembers which files were
handled, so after a crash or restart nothing is processed twice or lost. Each micro-batch
runs the same three stages as the batch pipeline and appends to the same lake.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from svs.config import Settings
from svs.ingest.run import VIDEO_EXTS
from svs.spark import jobs
from svs.spark.session import lake_dir

log = logging.getLogger("svs.spark.stream")


def video_files_stream(spark: SparkSession, inbox: Path, max_files: int = 8) -> DataFrame:
    """New video files under `inbox` as a streaming DataFrame of paths. `binaryFile` would read
    the bytes too, but only `path` is selected, so Spark never loads the videos into the JVM."""
    glob = "{" + ",".join(f"*{e}" for e in sorted(VIDEO_EXTS)) + "}"
    return (
        spark.readStream.format("binaryFile")
        # streams never infer a schema; this is binaryFile's fixed one
        .schema("path string, modificationTime timestamp, length long, content binary")
        .option("pathGlobFilter", glob)
        .option("recursiveFileLookup", "true")
        .option("maxFilesPerTrigger", max_files)  # bounded batches: steady latency under a flood
        .load(str(inbox))
        .select("path")
    )


def index_batch(
    spark: SparkSession,
    batch: DataFrame,
    batch_id: int,
    settings: Settings,
    embed_partitions: int,
    make_embedder=None,
) -> None:
    """foreachBatch: a micro-batch is a normal DataFrame, so the batch jobs apply unchanged."""
    paths = [r.path for r in batch.collect()]
    if not paths:
        return
    t0, lake = time.perf_counter(), lake_dir(settings)
    videos = jobs.segments_job(spark, paths, settings).cache()
    videos.write.mode("append").parquet(str(lake / "videos"))
    vectors = jobs.embed_job(spark, videos, settings, embed_partitions, make_embedder).cache()
    vectors.write.mode("append").parquet(str(lake / "vectors"))
    written = jobs.load_job(vectors, settings)
    failed = videos.where("NOT ok").count()
    videos.unpersist()
    vectors.unpersist()
    log.info("batch %d: %d videos (%d failed) -> %d points in %.1f s",
             batch_id, len(paths), failed, written, time.perf_counter() - t0)  # fmt: skip


def run_stream(
    spark: SparkSession,
    inbox: Path,
    settings: Settings,
    every: str = "10 seconds",
    embed_partitions: int = 1,
    once: bool = False,
    make_embedder=None,
):
    inbox.mkdir(parents=True, exist_ok=True)
    checkpoint = lake_dir(settings) / "_checkpoints" / "inbox"
    writer = (
        video_files_stream(spark, inbox)
        .writeStream.foreachBatch(
            lambda df, i: index_batch(spark, df, i, settings, embed_partitions, make_embedder)
        )
        .option("checkpointLocation", str(checkpoint))
    )
    # availableNow: process what is there now, then stop (tests, cron); else poll forever
    writer = writer.trigger(availableNow=True) if once else writer.trigger(processingTime=every)
    query = writer.start()
    log.info("watching %s every %s (checkpoint %s)", inbox, every, checkpoint)
    query.awaitTermination()
    return query
