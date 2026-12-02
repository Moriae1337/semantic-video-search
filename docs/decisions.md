# Decisions

Short log: what was decided and why. Newest at the bottom.

## Zone B / L1 (contract)

- **IDs.** `video_id` = sha1 of the file name (16 hex); `segment_id` = UUIDv5 of
  `video_id:index`. Why: Qdrant point ids must be int or UUID; deterministic ids make re-indexing
  idempotent and give the same ids on every machine.
- **Vectors per segment vs per frame.** Both supported (`SVS_VECTOR_MODE=segment|frame`), default
  `segment` (mean of frame vectors). Why: segment mode is smaller and simpler; frame mode may find
  short moments better. B4 will compare them with numbers.
- **Model marking.** One Qdrant collection per model + mode, plus a `model` payload field.
  Why: different models have different vector sizes, so they can't share one collection.
- **Normalized vectors, cosine distance.** Why: dot product = cosine, works the same in Qdrant,
  numpy and FAISS.
- **Library: open_clip.** Why: CLIP and SigLIP behind one API, model switched by two config
  strings. Default `ViT-B-32/laion2b_s34b_b79k`: small (512-d), fast on CPU, good quality.
- **fp16 on GPU only** (autocast), fp32 on CPU. Why: speed on GPU, CPU fp16 is slow/unsupported.
- **Config via pydantic-settings**, prefix `SVS_`, optional `.env`. Why: typed, validated, one place.

## Zone A (ingestion)

- **Fixed-length segments** (`SVS_SEGMENT_SECONDS`, default 5 s) as the first segmentation method.
  Why: simple, deterministic, easy to test; scene detection can be added later behind config.
- **Short tail is merged** into the previous segment if it is shorter than half a segment; a video
  shorter than one segment gives one segment `[0, duration]`. Why: no tiny segments with
  near-duplicate frames.
- **Frames at sub-interval centres** (4 frames in 0–5 s → 0.625, 1.875, 3.125, 4.375 s). Why: a
  frame never lands on a segment boundary, where cuts and black transition frames are likely.
- **Planning is separate from decoding** (`svs.ingest.segment.plan_segments` is pure math).
  Why: cheap and deterministic, so the expensive decoding can be split across workers (A3).
- **Decoding with PyAV.** Why: its wheels bundle FFmpeg (no system install, same on Windows and
  Linux), gives exact frame timestamps, and reads metadata without decoding.
- **One sequential decode pass per video** for all frames and thumbnails, instead of a seek per
  frame. Why: with 4 frames per 5 s, seeks land on keyframes and decode forward anyway; one pass
  is simpler and timestamps are exact. Revisit in A4 if decoding turns out to be the bottleneck
  (e.g. seek only across long gaps, or decode keyframes only).
- **Unreliable metadata is tolerated:** requests past the real end get the last frame; a decode
  error midway keeps what was decoded. Only a file with no frames at all is an `IngestError`.
- **Output layout** under `SVS_DATA_DIR`: `frames/<video_id>/<index:05d>/f{i}.jpg` + `thumb.jpg`,
  and `frames/<video_id>/manifest.json` with the `Video` and its `Segment`s. Why: one folder per
  video is easy to delete or copy; the manifest lets B3 read segments without re-probing.
- **Manifest is written last, atomically** (temp file + rename). Why: a manifest on disk means the
  video is fully done, so A3 can skip it on re-run; a crash midway leaves no manifest.
- **Thumbnail = frame at the segment midpoint**, short side `SVS_THUMBNAIL_SIZE` (180 px); frames
  `SVS_FRAME_SIZE` (336 px). Clips are cut on request (`clip_path = null`).
- **Parallelism: `ProcessPoolExecutor`** from the standard library, one video per task, N from
  `SVS_NUM_WORKERS`. Why: decoding and JPEG encoding are CPU-bound, so processes (not threads)
  use all cores; no extra dependency and no cluster to run. Ray/Dask stay an option if we need
  several machines. `--workers 1` runs in-process: easy to debug, and the A4 baseline.
- **Resume by manifest:** a video with a manifest is skipped. Failed files have no manifest, so
  they are retried on the next run. Report in `data/ingest_report.json`.
- **Duplicate file names are rejected** (both files fail), since `video_id` is derived from the name.

## Zone C (storage)

- **`VectorStore` protocol + `QdrantStore`** in `svs/store.py`. Why: the rest of the code never
  imports Qdrant, so FAISS or MongoDB Atlas Vector Search can be added as another class and
  compared in C4.
- **No-Docker option = Qdrant local mode** (`SVS_QDRANT_PATH=...`), same client API as the server.
  Tests use `:memory:`. Local mode does exact search and has no payload indexes, so it's for
  development and tests; benchmarks (C4) run on the server.
- **`video_id` keyword payload index** on the server, for fast per-video filters.
- **Upsert in batches of 256, `wait=True`.** Why: bounded request size; after `upsert` returns,
  the points are searchable (no surprises in tests and the eval script).

## Zone A / A1 (dataset)

- **MSR-VTT, full: 10,000 clips, ~41 h, ~6.5 GB, 20 captions per clip.** Why: captions are ground
  truth for B4 (query = caption, correct answer = its clip); size fits a laptop; standard
  benchmark, so our Recall@K can be compared with papers.
- **Source: Hugging Face mirror `AlexZigma/msr-vtt`, pinned revision.** The original Microsoft
  links are gone. Pinning makes downloads identical on every machine. We don't re-upload the
  videos anywhere (research dataset, not ours to redistribute): everyone runs the script.
- **Streamed extraction:** each clip is read out of the remote zip with HTTP range requests, no
  zip kept on disk (peak disk = final size); re-runs skip finished clips.
- **`data/sample/` = 20 random test clips (seed 0).** For CPU development and CI-sized runs.
- **Open:** clips are 10-30 s, so "find a moment inside a long video" needs a few long videos
  for the demo (e.g. Pexels, needs a free API key). Total is ~41 h, a bit under the 50 h target.

## Zone B / B3 (first indexing pipeline)

- **Index from manifests, not from videos.** `python -m svs.index` reads what zone A finished
  (`frames/*/manifest.json`), so ingestion (CPU, parallel) and embedding (GPU) run separately and
  each can be re-run alone. A queue-based CPU→GPU pipeline is a later optimisation.
- **Chunks of 512 segments** → embed → upsert. Why: flat memory on 10k videos, full GPU batches.
- **`Searcher` loads the model and store once** and is reused by the CLI, the API (C3) and B4.
  Frame mode over-fetches `k × frames_per_segment` hits and keeps each segment's best frame.

## Zone B / B4 (evaluation)

- **Ground truth = MSR-VTT test captions**, query = caption, answer = its clip, clip score = best
  segment. Why: no manual labelling needed, and numbers are comparable with papers.
- **Two galleries:** `test` (2,990 clips, exact numpy search, comparable to the "Full" split in
  papers) and `all` (10,000 clips through the real `Searcher` path, what users get).
- **Metrics: R@1/5/10, MedR, MRR.** Standard for text-to-video retrieval.

## Zone C (Qdrant Cloud)

- **Vectors go to the cloud by copy, not re-embedding** (`scripts/copy_index.py`): GPU work
  happens once locally, the cloud only serves search.
- **API key as `SecretStr`** (`SVS_QDRANT_API_KEY`, only in `.env` / env vars). It isn't shown in
  logs or reprs.
- **`exact=True` search option** for measuring what HNSW loses; used in benchmarks, never in the API.

## Zone C3 / D3 (API and UI)

- **One process: FastAPI with Gradio mounted at `/ui`.** The UI calls the same `SearchService` as
  `POST /search` in-process. Why: one CLIP model in memory, one port, which is what a
  single free container needs.
- **Model and Qdrant client load once at startup** (FastAPI `lifespan`), not per request.
- **Sync `def` endpoints.** CLIP and the Qdrant client block; FastAPI runs sync endpoints in a
  thread pool, so the event loop isn't blocked.
- **No clip cutting: the source video plus a `#t=start,end` media fragment.** The browser seeks
  with HTTP Range requests (Starlette serves them). Why: no FFmpeg per request and no clip
  storage. If raw videos aren't hosted (deployment), the thumbnail still works and clips can come
  later.
- **Only `data/frames`, `data/raw` and `data/sample` are served** (`MEDIA_DIRS`), never the whole
  data dir (`.env`, Qdrant files, reports). `sample` is on the list because ingesting
  `data/sample` is the documented dev flow, and its clips were otherwise unplayable. A clip
  outside these folders gets an empty `clip_url`, so the UI shows the thumbnail instead of a
  player that 404s.
- **Errors:** an empty query gives 422 (validation); a backend failure (Qdrant down) gives 503,
  not 500.
- **Gradio telemetry off** (`GRADIO_ANALYTICS_ENABLED=False`).

## Zone D3 (web UI)

- **React + TypeScript (Vite), not Gradio, as the main UI.** `web/` is built to `web/dist`, which
  the API serves at `/`; Gradio stays mounted at `/ui` as a zero-build fallback for a machine
  without Node. Why: full control over layout, states and the upload flow, and the result is a
  handful of static files — still one process and one port.
- **No UI framework, no CSS framework.** One stylesheet with design tokens, Montserrat bundled
  locally (`@fontsource-variable/montserrat`, no Google Fonts request, works offline at the
  defense). Why: the page is small; a framework would be most of the bundle.
- **The UI talks HTTP, never Python.** Types in `web/src/api.ts` mirror `svs/schemas.py` by hand;
  changing the contract means changing both (the API tests cover the shapes).
- **Same origin in production, Vite proxy in development.** `npm run dev` forwards `/search`,
  `/videos`, `/health` and `/media` to uvicorn, so there is no CORS middleware anywhere.
- **Four explicit states** — idle, searching (skeletons), nothing found, API unavailable — are a
  union type, so the page can never show two of them at once. "API unreachable" (fetch threw) is
  told apart from "the API answered with an error", because the fix differs.
- **Playback: the source video with `#t=start,end`,** plus `onLoadedMetadata`/`onTimeUpdate`
  guards that seek to the segment and pause at its end, since browsers honour the fragment
  inconsistently.
- **A hit opens in a full-width panel under its row,** the way image search does, instead of
  playing inside the 250 px card or taking over the screen in a modal: the player is large, the
  neighbouring hits stay visible, and ← / → walk the results without closing anything. The panel
  is a grid child spanning every column, so the real column count has to be measured
  (`auto-fill` + `ResizeObserver`); the little arrow is positioned in CSS from that count, so it
  keeps pointing at the right card while the window is resized.
- **Search and upload are two tabs, not one scrolling page.** Searching is what the demo is
  about; uploading is a separate intent and gets the whole page when chosen. While a video is
  still being processed the "Add a video" tab keeps a dot, so progress is visible from search.
- **K lives inside the search field** (a plain `<select>`), not as a control of its own. It is a
  detail of the query, it is rarely changed, and the row under the bar stays for example queries.
- **Upload with XHR, not fetch**, for upload progress; then the job is polled every 1.5 s, and
  polling stops when nothing is active (the list is also refreshed when the upload tab opens).

## Zone C3 (upload and processing status)

- **`POST /videos` returns 202 as soon as the file is on disk**, processing continues in one
  background worker thread (`svs/jobs.py`): cut → embed → upsert. Why: one worker keeps search
  responsive and stops two uploads from fighting over the model; a real queue (Celery, RQ) would
  need another service for no benefit at this size.
- **Jobs live in memory.** After a restart, `GET /videos/{id}` of an already processed video
  reports `done` from its manifest on disk, so the UI never shows a stuck "processing".
- **Uploads land in `data/raw/uploads/`** — under `data/raw`, so the clip is playable through
  `/media` with no extra mount. The name is sanitised and the `video_id` is derived from it, so
  uploading the same name twice overwrites the file and re-writes its points instead of
  duplicating them.
- **Limits:** extension allowlist (415), `SVS_MAX_UPLOAD_MB` checked as the file is written to
  `data/raw/uploads` (413, the partial file is deleted), empty file or missing extension (422). A file that cannot be decoded
  fails the *job*, not the request: the UI shows the reason on the row.

## Zone D (MCP server for agents)

- **The search as MCP tools** (`svs.mcp_server`, stdio): an agent rewrites the user's request in
  English, calls `search_videos`, checks thumbnails and can retry. Same `SearchService` as the
  API and UI, so no separate search logic.
- **Text plus thumbnails in every answer.** Thumbnails are ~1 KB each; with at most 12 hits the
  agent's context stays small. `with_images=false` gives text only.
- **The model loads in a background thread at startup.** The MCP handshake stays ~1.5 s, and by
  the first question CLIP is ready (the first call took 36 s without warm-up, 0.7 s with it).
- **Tool descriptions and server instructions are part of the interface:** they tell the agent
  that CLIP wants English, visual descriptions, and what a good score looks like.
- **stdout is the protocol.** Logs go to stderr only; `httpx` request logs are muted.

## Deployment (Render + ONNX)

- **Render, not HF Spaces.** In 2026 HF made Docker/Gradio Spaces on free CPU a PRO feature.
  Render's free web service is free without a card but has 512 MB RAM and 0.1 CPU.
- **CLIP text encoder on ONNX Runtime, no torch on the server.** The server only embeds queries,
  so the text tower alone is exported (`scripts/export_onnx.py`). Checked: tokens identical to
  open_clip on 2,000 captions, cosine to torch ≥ 0.999996, Recall@K unchanged.
- **fp16, not int8.** Dynamic int8 broke the vectors (cosine 0.77), weight-only int8 kept them
  but ran 3x slower, int4 lost quality (0.98). ~100 MB of the model is the token-embedding
  table, which matmul quantization doesn't touch. fp16 halves the file with the same vectors.
- **ORT tuned for memory:** no memory arena, basic graph optimization. ~230 MB for the encoder
  process instead of ~470 MB, for ~10–20 ms more per query.
- **Light HTML page instead of Gradio on the server** (`SVS_UI_KIND=html`); Gradio stays the
  local UI. The `api` extra no longer pulls Gradio (`ui` extra).
- **One container: API + page + MCP (`/mcp`, streamable HTTP, stateless).** MCP routes join the
  FastAPI app; its session manager runs in the app's lifespan. Host check allows localhost and
  `RENDER_EXTERNAL_HOSTNAME`.
- **Assets from a private HF dataset on start** (model + thumbnails + manifests), so the image
  holds no data. Two HF tokens: write on the laptop, read-only on the server.
- **No source videos in the cloud:** `clip_url` is empty when the file isn't there, and the page
  shows the thumbnail instead of a player.
- **Global rate limit** (`SVS_SEARCH_RATE_PER_MINUTE`, 429 above it) protects the free CPU and
  Qdrant quota. `/healthz` for the platform's checks doesn't call Qdrant.

## Deployment (Cloudflare Pages + R2)

- **UI on Pages, API stays on Render.** Pages serves static files only; Cloudflare's Python
  Workers have 128 MB and can't run ONNX Runtime + the Qdrant client. The UI calls the API
  cross-origin (`VITE_API_BASE_URL` at build time, `SVS_CORS_ORIGINS` on the API, GET/POST only).
- **Videos in a private R2 bucket, not public.** MSR-VTT is not ours to redistribute. The API
  hands out `/clip/<video_id>`, a stable link that redirects to a presigned URL living
  `SVS_CLIP_LINK_TTL` (1 h). Stable, so links in chat/MCP answers don't rot; short-lived
  underneath, so the bucket can't be crawled. R2 over S3: 10 GB free (we need 6.7) and no
  egress fees, which is what video playback costs elsewhere.
- **Signing by hand (SigV4, stdlib), not boto3, on the server.** Importing boto3 + a client
  costs +42 MB (measured) on a 512 MB server already at ~480 MB. Presigning is an HMAC chain, no
  network; ~40 lines, checked against the AWS docs example and byte-for-byte against boto3.
  boto3 stays for uploading (`scripts/upload_videos.py`, our machine, extra `r2`).
- **Keys by video id** (`videos/<video_id>.mp4`), not by file name: ids are what the index knows.
- **No uploads on the deployed UI.** `/health` reports `uploads: false` without PyAV, and the UI
  hides the tab instead of failing with 503.

## Spark pipeline (A4 / C4)

- **Spark wraps the existing code, it doesn't replace it.** Decoding (`process_video`), CLIP
  (`segments_to_points`) and Qdrant writes (`QdrantStore.upsert`) run unchanged inside Spark tasks
  (`svs/spark/tasks.py`). The local process pool (`svs.ingest`) stays for quick dev runs; Spark
  is the scalable path: the same job runs on `local[N]` or a cluster by changing `--master`.
- **Partition functions, not per-row lambdas.** The CLIP model and the Qdrant client are created
  once per partition (and the model cached per Python worker, `spark.python.worker.reuse`).
- **~8 tasks per core in stage 1.** Video lengths vary 10x; with many small tasks Spark gives the
  next one to whichever core frees up first (dynamic load balancing). Not one video per task:
  each task costs ~70 ms of scheduling, which on 200 short clips was half the run (measured).
- **Parquet lake between stages** (`data/lake/videos`, `data/lake/vectors`). Each stage can be
  re-run alone: a new model re-embeds from the lake without decoding a single video again.
  Segments stay nested in the video row (one write per video); `explode` flattens them.
- **Failures are data.** A broken video becomes a row with `ok=false` and the error instead of an
  exception: Spark would retry the task and then fail the whole stage for one bad file.
- **Exact kNN as MapReduce.** Map: each partition scores its vectors against all queries (one
  matrix product per block) and keeps a local top-K; `reduceByKey` merges top-K lists (combiner
  inside partitions, then a shuffle of only partitions x queries x K pairs). This is the ground
  truth for HNSW recall at sizes where one machine's RAM wouldn't hold the vectors.
- **Structured Streaming with a folder source**, not Kafka: new files in an inbox are the stream;
  the checkpoint gives exactly-once per file. `foreachBatch` reuses the batch jobs unchanged.
- **Qdrant writes:** a server/cloud accepts parallel upserts from all partitions; the embedded
  local mode is a single process with a file lock, so then the driver writes alone.
- **Linux/WSL only.** Spark's local file I/O on native Windows needs Hadoop's `winutils.exe`,
  which only exists as third-party builds. `scripts/setup_spark.sh` sets up WSL; CI runs the
  Spark tests on Ubuntu with Java 17.
- **Keep ViT-B-32 after the model comparison.** ViT-L-14 is +4.2 R@1 but 8x slower to index and
  too heavy for the CPU-only demo host; it is the choice for a large archive on a GPU server.
- **One collection, both int8 and float32.** Scalar quantization is stored next to the original
  vectors; a query picks either with `QuantizationSearchParams(ignore=...)`, so the scale
  benchmark compares them without a second upload.
