"""A SparkSession set up for this project (local mode by default)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from svs.config import Settings


def lake_dir(settings: Settings) -> Path:
    return settings.data_dir / "lake"


def make_spark(
    master: str = "local[*]",
    app: str = "svs",
    driver_memory: str = "6g",
    conf: dict[str, str] | None = None,
):
    """`local[N]`: one JVM, N task slots; each task runs our Python code in a worker process.
    The same code runs on a cluster with `master="spark://host:7077"` (or YARN/Kubernetes)."""
    from pyspark.sql import SparkSession

    # Workers must use this interpreter (with svs installed), not whatever `python` is on PATH
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.master(master)
        .appName(app)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.python.worker.reuse", "true")  # keep loaded models between tasks
        .config("spark.sql.shuffle.partitions", "64")
    )
    for key, value in (conf or {}).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
