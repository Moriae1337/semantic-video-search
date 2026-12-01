"""Batch and streaming processing on Apache Spark: videos -> Parquet data lake -> Qdrant.

The same zone A/B/C code runs inside Spark tasks; Spark adds the parts a big dataset needs:
partitioning over N cores (or N machines), retries of failed tasks, a columnar data lake
(Parquet) between the stages, SQL over it, and a streaming source for new videos.

    data/lake/videos/    one row per video, its segments nested   (stage 1: map, CPU)
    data/lake/vectors/   one row per index point, vector included  (stage 2: map, GPU/CPU)
    Qdrant               points upserted partition by partition    (stage 3: sink)

    python -m svs.spark run data/raw/msrvtt/videos --cores 8   # all three stages
    python -m svs.spark stats                                  # Spark SQL over the lake
    python -m svs.spark knn                                    # exact top-K (MapReduce) vs HNSW
    python -m svs.spark stream data/inbox                      # index videos dropped there

Runs on Linux/macOS (or WSL): Spark's file I/O on native Windows needs Hadoop's winutils.
"""
