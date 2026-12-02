# Big data pipeline on Apache Spark

Video is the heaviest kind of unstructured data. The system turns it into something structured
and searchable: 10k videos (6.7 GB, ~41 h) become 29k segments, 117k frames and a 155 MB
vector index that answers a text query in ~100 ms. Spark runs the offline part of that
transformation and scales it over cores (or machines); Qdrant serves the online part.

```
                       batch (Spark)                                      online
 videos ──map──> data/lake/videos ──map──> data/lake/vectors ──sink──> Qdrant <── query (API, MCP)
 (6.7 GB)  decode    (Parquet,        CLIP     (Parquet,         upsert   (HNSW)
           frames     segments nested)  GPU      512-d vectors)
              ▲
 data/inbox ──┘ Structured Streaming: new files -> same stages, appended (micro-batches)

 data/lake/* ──> Spark SQL statistics          data/lake/vectors ──> exact kNN (MapReduce)
                                                                     = ground truth for HNSW
```

| Big data "V" | Here |
|---|---|
| Volume | 6.7 GB of video -> 117k frames -> 29k vectors (155 MB index) |
| Variety | video, JPEG frames, text captions, vectors, metadata in one pipeline |
| Velocity | new videos indexed within seconds (streaming); queries ~100 ms |
| Veracity | Recall@K on human captions (B4); exact kNN measures what HNSW loses |
| Value | find a 5-second moment by describing it, no tags or manual labels |

## Run it (Linux, macOS or WSL)

Spark needs Java 17. On native Windows its file I/O needs Hadoop's `winutils.exe`, so use WSL.

```bash
sudo apt-get install -y openjdk-17-jdk-headless     # WSL: wsl -u root -- apt-get install ...
bash scripts/setup_spark.sh                          # ~/svs-venv with torch + pyspark
source ~/svs-venv/bin/activate
export SVS_DATA_DIR=/mnt/c/Projects/semantic-video-search/data   # WSL: data stays on C:

python -m svs.spark run $SVS_DATA_DIR/raw/msrvtt/videos       # videos -> lake -> Qdrant
python -m svs.spark stats                                      # Spark SQL over the lake
python -m svs.spark knn --queries 500                          # exact top-K vs HNSW
python -m svs.spark knn --queries 100 --copies 30              # the same at ~900k vectors
python -m svs.spark stream data/inbox                          # then drop .mp4 files there
SVS_QDRANT_URL=http://localhost:6333 python -m svs.spark scale   # search latency vs index size
python -m svs.spark models ViT-L-14/laion2b_s32b_b82k ViT-B-16-SigLIP/webli   # re-embed, compare
python scripts/bench_spark.py $SVS_DATA_DIR/raw/msrvtt/videos --videos 200 --pool
```

`--cores N` limits local mode to N cores; `--master spark://host:7077` runs the same jobs on a
cluster (every worker needs the package and access to the data, e.g. a shared disk or S3).

## The stages

**1. Videos -> segments (map, CPU).** `parallelize(paths, 8 × cores)`: many small tasks, so a
core that drew long videos doesn't keep the others waiting (dynamic load balancing). Each task runs
the zone A code unchanged: probe, plan 5-second segments, decode 4 frames + a thumbnail per
segment. Output: one row per video, segments nested; a broken video is a row with `ok=false`
and the error, not a failed job.

**2. Segments -> vectors (map, GPU).** `explode` the nested segments, `repartition(P)`, and in
each partition embed in batches with CLIP. The model is loaded once per Python worker; P = how
many model copies run at once (1-2 on one GPU, one per core on CPU).

**3. Vectors -> Qdrant (sink).** `foreachPartition`-style upsert with one client per partition;
ids are deterministic (`segment_id`), so a retried task overwrites instead of duplicating.

Parquet between the stages makes each stage re-runnable alone: a new model re-embeds from
`lake/videos` without decoding a single video again.

## Exact kNN as MapReduce

HNSW is approximate. To know how much it loses we need the true top-K, which means comparing a
query with every vector. On Spark:

```
map:      partition of vectors ──(block @ queries.T)──> (query_id, local top-K)   per partition
combine:  reduceByKey merges top-K lists inside a partition first (map-side combine)
shuffle:  only n_partitions × n_queries × K small pairs move, never the vectors
reduce:   (query_id, [top-K lists]) ──merge──> (query_id, global top-K)
```

`merge_topk` is associative and commutative, which is exactly what lets Spark combine partial
results in any order. `--copies N` grows the gallery with perturbed copies of each vector
(same clusters, N+1 times the size) to measure the exact search at sizes where it gets
expensive. Results: see *Measurements*.

## Structured Streaming

The inbox folder is an unbounded table of files. Every trigger gets only the new ones
(`maxFilesPerTrigger` bounds a micro-batch), `foreachBatch` runs the three batch stages on
them and appends to the lake, and the checkpoint remembers handled files: after a restart
nothing is lost or indexed twice. No Kafka needed for a folder source; the same code takes a
Kafka source by changing `readStream.format`.

## Measurements

One laptop: Intel Core 9 270H (20 logical CPUs, P- and E-cores; Spark gets up to 16),
RTX 5070 Laptop GPU, WSL 2 Ubuntu with 15 GB RAM, Spark `local[N]`. Charts for the deck come from `scripts/slide_charts.py`
(`docs/charts/*.svg`).

### Scaling with cores (A4)

`scripts/bench_spark.py --videos 2000`: 2,000 videos, 8.11 h of video, stage 1 only
(decode, cut, frames). The same work on a plain `ProcessPoolExecutor` is the baseline: it
shows what Spark itself costs.

![Throughput against cores](charts/scaling.en.svg)

| Cores | Spark, s | Process pool, s | Speedup | × realtime |
|---:|---:|---:|---:|---:|
| 1 | 199.2 | 195.7 | 1.00 | 147 |
| 2 | 113.2 | 113.6 | 1.76 | 258 |
| 4 | 68.9 | 67.0 | 2.89 | 424 |
| 8 | 46.9 | 47.6 | 4.25 | 623 |
| 16 | 37.0 | 36.5 | 5.38 | 789 |

Videos on the Linux disk, `SVS_DECODE_THREADS=1`. Amdahl fit: parallel fraction 0.87,
ceiling 7.7×. Two other setups, same 2,000 videos:

- **Videos on `C:` read through WSL's 9P bridge:** 1 core 210.5 s, 16 cores 50.6 s
  (4.2×, 576× realtime). Slower everywhere: the disk, not the CPU, sets the 1-core time.
  Data locality is the first rule of big data, and it shows on one laptop.
- **Linux disk, FFmpeg's own decoder threads on (default):** 1 core 118.7 s, 16 cores 46.8 s
  (2.5×). One "core" quietly uses several, so the baseline looks fast and the tasks then
  compete for cores. One decoder thread per task leaves the scheduling to Spark and wins
  from 8 cores up.

Spark and the pool stay within 2 % of each other from 2 cores up: at this task size (8 tasks
per core, ~16 videos per task) the framework's overhead is noise. With one video per task
it was not: ~70 ms of scheduling per task, which is why tasks are batched.

### Full run

`python -m svs.spark --cores 16 --memory 10g run data/raw/msrvtt/videos` on all of MSR-VTT,
videos on the Linux disk, `SVS_DECODE_THREADS=1`, local Qdrant as the sink.

![Stage times of the full run](charts/stages.en.svg)

| Stage | What | Time |
|---|---|---:|
| 1 · decode (CPU, 16 cores) | 10,000 videos, 41.28 h → 29,234 segments, 116,936 frames | 186 s (799× realtime) |
| 2 · CLIP (GPU, 2 partitions) | 116,936 frames → 29,234 vectors, incl. model load | 316 s (370 frames/s) |
| 3 · load (driver) | 29,234 points into local Qdrant | 156 s |

0 of 10,000 videos failed. `python -m svs.spark stats` then answers in Spark SQL: every clip is
320×240; 82 % are 10–20 s long; 2.9 segments per video; 0.019 CPU-seconds of decoding per
second of video. Stage 3 is slow only because local-mode Qdrant is a single-writer file; against
a Qdrant server the sink runs in parallel from the executors.

### Exact kNN as MapReduce

`python -m svs.spark knn --queries 500` and `knn --queries 100 --copies 30`, 16 partitions:

| Gallery | Vectors | Queries | Spark exact, total | Per query |
|---|---:|---:|---:|---:|
| MSR-VTT, real | 29,234 | 500 | 3.5 s | 7.0 ms |
| ×31: real + 30 perturbed copies each | 906,254 | 100 | 41.9 s | 418.9 ms |

- **Correctness:** on the real gallery, Spark's top-10 equals the top-10 of Qdrant's own exact
  search (local mode, 65.6 ms per query) for all 500 queries: recall 1.0.
- **Scale:** 31× the vectors cost 60× per query, because the smaller batch (100 queries)
  amortises the job's fixed cost over fewer queries. The work per partition is one matrix
  multiply, so more partitions or machines shorten it.
- Spark answers a batch; HNSW answers one query (36 ms on Qdrant Cloud, 92.5 % of the exact
  top-10). The kNN job is the ground truth for recall, not a replacement for the index.

### Search at scale (C4)

`python -m svs.spark scale` against a local Qdrant 1.20.3 server: the gallery is grown with
perturbed copies (0, 3, 9, 30 per vector), Spark upserts it from 16 partitions, Qdrant builds the
HNSW graph (m = 16, ef_construct = 100) with int8 scalar quantization alongside. 300 test
captions, top-10, p50 of single queries; recall is against exact search on the same collection.
Text encoding on the GPU adds 8 ms per query.

![Search latency vs index size](charts/latency.en.svg)

| Vectors | Spark upsert | HNSW build | Exact | HNSW, ef 128 | HNSW + int8, ef 128 |
|---:|---:|---:|---:|---:|---:|
| 29,234 | 4.6 s | 2 s | 2.5 ms | 3.2 ms · recall 99.3 % | 2.0 ms · 99.3 % |
| 116,936 | 13.8 s | 4 s | 8.0 ms | 2.4 ms · 95.5 % | 2.4 ms · 95.3 % |
| 292,340 | 31.9 s | 6 s | 20.0 ms | 2.8 ms · 92.6 % | 2.2 ms · 93.3 % |
| 906,254 | 113.5 s | 28 s | 79.6 ms | 2.9 ms · 85.4 % | 2.6 ms · 85.6 % |

- **Exact search is linear:** 31× the vectors, 32× the time. HNSW stays at 2–3 ms.
- **Recall drops with the copies, not with size alone.** Every clip at 906k has 30
  near-identical neighbours, so the top-10 is a set of almost-ties; that is a hard case on
  purpose. At ef 64 recall at 906k falls to 73 %, so ef is the knob to turn as the index grows.
- **int8 costs nothing here:** same recall (rescoring with 2× oversampling) and 443 MB instead of
  1,770 MB of vectors at 906k.

### Model comparison (B4)

`python -m svs.spark models <name/pretrained>...` re-runs only stage 2 (CLIP on the GPU) over the
frames already in the lake, writes `lake/vectors__<collection>`, and scores exact R@K on the 2,990
test captions (Full split, one caption per video).

| Model | Params | Dim | R@1 | R@5 | R@10 | MedR | Embedding 41 h of video | Index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-B-32 / laion2b_s34b_b79k (ours) | 151 M | 512 | 23.5 | 43.5 | 53.2 | 8 | 203 s · 577 frames/s | 57 MB |
| ViT-B-16 / laion2b_s34b_b88k | 150 M | 512 | 26.0 | 44.8 | 54.4 | 8 | 468 s · 250 frames/s | 57 MB |
| ViT-B-16-SigLIP / webli | 203 M | 768 | 25.8 | 45.9 | 54.4 | 8 | 528 s · 222 frames/s | 86 MB |
| ViT-L-14 / laion2b_s32b_b82k | 428 M | 768 | 27.7 | 48.8 | 58.3 | 6 | 1,619 s · 72 frames/s | 86 MB |

ViT-L-14 gains 4.2 points of R@1 for 8× the GPU time and a 1.5× larger index. We keep ViT-B-32
for the demo (CPU-only hosting, fast indexing); for a large archive on a GPU server ViT-L-14 is
the better trade, and switching is a config change plus a re-run of stage 2.
