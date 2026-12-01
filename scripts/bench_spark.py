"""A4: how video processing scales with cores on Spark (and against a plain process pool).

    python scripts/bench_spark.py data/raw/msrvtt/videos --videos 200 --cores 1 2 4 8 16
    python scripts/bench_spark.py ... --pool     # also time svs.ingest's ProcessPoolExecutor

The same fixed set of videos is decoded into frames + thumbnails (stage 1 of the pipeline)
with local[1], local[2], ... Each run writes into its own empty temp folder, so nothing is
skipped as "already done" and the real data dir is untouched.

Output: data/bench/spark_scaling.json and .png: time, speedup, efficiency per core count, and
the parallel fraction p from Amdahl's law, S(n) = 1 / ((1 - p) + p / n), fitted to the speedups.
p says what more cores can still give: the limit is S = 1 / (1 - p).
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from svs.config import get_settings
from svs.ingest.run import find_videos, ingest_folder


def amdahl_fraction(cores: list[int], speedups: list[float]) -> float:
    """Least-squares p in 1/S = (1 - p) + p/n, which is linear in p: 1/S - 1 = p (1/n - 1)."""
    x = np.array([1 / n - 1 for n in cores])
    y = np.array([1 / s - 1 for s in speedups])
    return float(np.clip((x @ y) / (x @ x), 0, 1)) if (x @ x) else 1.0


def time_spark(paths: list[str], cores: int, base_settings, scratch: Path) -> float:
    from svs.spark.jobs import segments_job
    from svs.spark.session import make_spark

    data = scratch / f"spark_{cores}"
    s = base_settings.model_copy(update={"data_dir": data})
    spark = make_spark(f"local[{cores}]", f"bench-{cores}")
    try:
        t0 = time.perf_counter()
        df = segments_job(spark, paths, s, force=True)
        df.write.mode("overwrite").parquet(str(data / "lake" / "videos"))
        took = time.perf_counter() - t0
        failed = spark.read.parquet(str(data / "lake" / "videos")).where("NOT ok").count()
    finally:
        spark.stop()
        shutil.rmtree(data, ignore_errors=True)
    if failed:
        print(f"  ({failed} videos failed)")
    return took


def time_pool(folder: Path, cores: int, base_settings, scratch: Path) -> float:
    data = scratch / f"pool_{cores}"
    s = base_settings.model_copy(update={"data_dir": data})
    t0 = time.perf_counter()
    ingest_folder(folder, s, workers=cores, force=True)
    took = time.perf_counter() - t0
    shutil.rmtree(data, ignore_errors=True)
    return took


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--videos", type=int, default=200)
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--pool", action="store_true", help="also time the process pool")
    parser.add_argument("--scratch", type=Path, help="temp folder (default: system temp)")
    parser.add_argument("--tag", default="", help="suffix of the output files, e.g. linux_disk")
    args = parser.parse_args()

    s = get_settings()
    videos = find_videos(args.folder)[: args.videos]
    paths = [str(p.resolve()) for p in videos]
    scratch = Path(tempfile.mkdtemp(prefix="svs_bench_", dir=args.scratch))
    pool_dir = scratch / "pool_input"  # the pool takes a folder: link the same videos into one
    if args.pool:
        pool_dir.mkdir()
        for p in videos:
            (pool_dir / p.name).symlink_to(p.resolve())

    rows = []
    try:
        for n in args.cores:
            row = {"cores": n, "spark_s": round(time_spark(paths, n, s, scratch), 2)}
            if args.pool:
                row["pool_s"] = round(time_pool(pool_dir, n, s, scratch), 2)
            rows.append(row)
            print(row)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    from svs.ingest.probe import probe_video

    seconds = sum(probe_video(p).duration for p in videos)
    base = rows[0]["spark_s"] * rows[0]["cores"]  # time on one core (first row is usually 1)
    for r in rows:
        r["speedup"] = round(base / r["spark_s"], 2)
        r["efficiency"] = round(r["speedup"] / r["cores"], 2)
        r["x_realtime"] = round(seconds / r["spark_s"], 1)
    p = amdahl_fraction([r["cores"] for r in rows], [r["speedup"] for r in rows])
    out = {
        "tag": args.tag,
        "decode_threads": s.decode_threads,
        "videos": len(videos),
        "video_hours": round(seconds / 3600, 2),
        "frames_per_video_segment": s.frames_per_segment,
        "amdahl_parallel_fraction": round(p, 4),
        "amdahl_max_speedup": round(1 / (1 - p), 1) if p < 1 else None,
        "runs": rows,
    }
    dest = s.data_dir / "bench"
    dest.mkdir(parents=True, exist_ok=True)
    name = "spark_scaling" + (f"_{args.tag}" if args.tag else "")
    (dest / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    _chart(rows, p, dest / f"{name}.png")


def _chart(rows: list[dict], p: float, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no chart")
        return
    cores = [r["cores"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.plot(cores, cores, "--", color="#999", label="ideal (linear)")
    grid = np.linspace(1, max(cores), 100)
    ax.plot(grid, 1 / ((1 - p) + p / grid), ":", color="#c60", label=f"Amdahl, p = {p:.3f}")
    ax.plot(cores, [r["speedup"] for r in rows], "o-", color="#06c", label="Spark, measured")
    if "pool_s" in rows[0]:
        base = rows[0]["pool_s"] * rows[0]["cores"]
        ax.plot(cores, [base / r["pool_s"] for r in rows], "s-", color="#3a3",
                label="process pool, measured")  # fmt: skip
    ax.set(xlabel="cores", ylabel="speedup", title="Video processing: speedup vs cores")
    ax.set_xticks(cores)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    print(f"chart: {path}")


if __name__ == "__main__":
    main()
