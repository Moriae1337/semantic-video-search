"""CLI: python -m svs.spark {run,stats,knn,stream} ... (see svs/spark/__init__.py)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from svs.config import get_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m svs.spark", description=__doc__)
    parser.add_argument("--master", help="Spark master (default local[CORES])")
    parser.add_argument("--cores", type=int, default=0, help="local mode cores, 0 = all")
    parser.add_argument("--memory", default="6g", help="driver memory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="videos -> lake (Parquet) -> Qdrant")
    run.add_argument("folder", type=Path)
    run.add_argument("--limit", type=int, help="first N videos only")
    run.add_argument("--embed-partitions", type=int, default=0, help="0: 2 on GPU, cores on CPU")
    run.add_argument("--force", action="store_true", help="re-decode videos that have a manifest")
    run.add_argument("--no-load", action="store_true", help="stop after the lake, skip Qdrant")

    sub.add_parser("stats", help="Spark SQL statistics over the lake")

    knn = sub.add_parser("knn", help="exact top-K on Spark vs HNSW in Qdrant")
    knn.add_argument("--queries", type=int, default=200)
    knn.add_argument("-k", type=int, default=10)
    knn.add_argument("--copies", type=int, default=0, help="add N noisy copies of each vector")

    scale = sub.add_parser("scale", help="search latency vs index size on a Qdrant server (C4)")
    scale.add_argument("--copies", type=int, nargs="+", default=[0, 3, 9, 30])
    scale.add_argument("--queries", type=int, default=300)
    scale.add_argument("--ef", type=int, nargs="+", default=[16, 32, 64, 128])

    models = sub.add_parser("models", help="re-embed the lake with other models, R@K (B4)")
    models.add_argument(
        "tags", nargs="+", help="open_clip name/pretrained, e.g. ViT-L-14/laion2b_s32b_b82k"
    )
    models.add_argument("--embed-partitions", type=int, default=2)

    stream = sub.add_parser("stream", help="index videos dropped into a folder")
    stream.add_argument("inbox", type=Path)
    stream.add_argument("--every", default="10 seconds")
    stream.add_argument("--once", action="store_true", help="process what is there, then stop")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")  # fmt: skip

    from svs.embeddings import resolve_device
    from svs.spark import jobs
    from svs.spark.session import make_spark

    s = get_settings()
    master = args.master or f"local[{args.cores or '*'}]"
    spark = make_spark(master, f"svs-{args.cmd}", args.memory)
    gpu = resolve_device(s.device).startswith("cuda")
    try:
        if args.cmd == "run":
            from svs.ingest.run import find_videos

            paths = [str(p.resolve()) for p in find_videos(args.folder)][: args.limit]
            parts = args.embed_partitions or (2 if gpu else spark.sparkContext.defaultParallelism)
            out = jobs.run_pipeline(spark, paths, s, parts, args.force, load=not args.no_load)
        elif args.cmd == "stats":
            out = jobs.stats_job(spark, s)
        elif args.cmd == "knn":
            out = jobs.knn_job(spark, s, args.queries, args.k, args.copies)
        elif args.cmd == "scale":
            from svs.spark.bench import scale_job

            out = scale_job(spark, s, args.copies, args.queries, ef=args.ef,
                            partitions=spark.sparkContext.defaultParallelism)  # fmt: skip
        elif args.cmd == "models":
            from svs.spark.bench import models_job

            out = models_job(spark, s, args.tags, args.embed_partitions)
        else:
            from svs.spark.streaming import run_stream

            run_stream(spark, args.inbox, s, args.every, 1 if gpu else 2, once=args.once)
            out = {"stream": "stopped"}
        print(json.dumps(out, indent=1, default=str))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
