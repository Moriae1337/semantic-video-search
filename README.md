# Semantic Video Search

[![CI](https://github.com/Moriae1337/semantic-video-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Moriae1337/semantic-video-search/actions/workflows/ci.yml)

Find moments inside videos with a text query ("a dog running on the beach").
Videos are cut into segments, frames are embedded with CLIP-like models,
vectors go to Qdrant, and search returns segments with timestamps.

- Backlog and team agreements: [`docs/backlog.md`](docs/backlog.md)
- Data contract between zones: [`docs/interfaces.md`](docs/interfaces.md)
- Decisions log: [`docs/decisions.md`](docs/decisions.md)
- Free cloud deployment plan: [`docs/deployment.md`](docs/deployment.md)
- Search quality (Recall@K): [`docs/evaluation.md`](docs/evaluation.md)
- Problem, users and scope (D1): [`docs/problem-statement.md`](docs/problem-statement.md)
- Review of existing solutions (D2): [`docs/existing-solutions.md`](docs/existing-solutions.md)
- Demo script for the defense (D4): [`docs/demo-script.md`](docs/demo-script.md)
- Defense slides (D5), open in a browser: [`docs/presentation.html`](docs/presentation.html)
- What to say on each slide (D5): [`docs/presentation-text.md`](docs/presentation-text.md)
- Ukrainian / українською: [`docs/presentation-uk.html`](docs/presentation-uk.html) ·
  [`docs/presentation-text-uk.md`](docs/presentation-text-uk.md) ·
  [`docs/demo-script-uk.md`](docs/demo-script-uk.md)

## Install

Python 3.10+. Commands below use [uv](https://docs.astral.sh/uv/); plain `pip` works the same.

### CPU (most of the team)

```bash
uv venv -p 3.12
uv pip install -e ".[ml,ingest,store,api,ui,mcp,onnx,dev]"
```

### GPU (NVIDIA, incl. RTX 50-series)

RTX 50-series (Blackwell) needs PyTorch built for **CUDA 12.8 or newer**. Install torch from the
PyTorch index first, then the project:

```bash
uv venv -p 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[ml,ingest,store,api,ui,mcp,onnx,dev]"
```

Your NVIDIA driver must support CUDA 12.8 (`nvidia-smi` shows "CUDA Version: 12.8" or higher).
On Windows this works natively; WSL2 also works.

### Check the environment

```bash
python scripts/check_env.py            # uses SVS_DEVICE (default: auto)
python scripts/check_env.py --device cuda
```

Prints versions and device, embeds one image and two texts, and ends with `OK`.
The first run downloads the model (~600 MB) into the Hugging Face cache.

## Ingest videos (zone A)

```bash
python -m svs.ingest data/sample --workers 4   # folder -> data/frames/<video_id>/...
```

Cuts every video into segments, saves frames and thumbnails, and writes
`data/frames/<video_id>/manifest.json` per video. Re-running skips finished videos (`--force` to
redo them). Broken files are logged and listed in `data/ingest_report.json`; the exit code is 1
if any file failed.

## Index and search

```bash
python -m svs.index                                   # processed videos -> CLIP -> Qdrant
python -m svs.search "a doctor operating on a patient" -k 5
```

Quality on MSR-VTT test captions: `python -m svs.evaluate --gallery test` (see
[`docs/evaluation.md`](docs/evaluation.md)).

Without a Qdrant server, set `SVS_QDRANT_PATH=data/qdrant` (embedded local mode).
For Qdrant Cloud, set `SVS_QDRANT_URL` and `SVS_QDRANT_API_KEY` in `.env` (and no `SVS_QDRANT_PATH`);
`python scripts/copy_index.py` copies a local index there without re-embedding, and
`python scripts/bench_search.py` compares HNSW with exact search.
On a GPU set `SVS_DEVICE=cuda`.

## API and web UI

Build the UI once (Node 20+), then start the API:

```bash
cd web && npm install && npm run build && cd ..
```

```bash
uvicorn svs.api:app --port 8000     # loads CLIP once, connects to Qdrant
```

- http://localhost:8000 — the web UI (React + TypeScript, `web/`): query field, K selector,
  results with thumbnails, score and timestamps, playback of the found moment, video upload with
  a live processing status;
- http://localhost:8000/ui — the same search as a Gradio page. It needs no Node build, so it is
  the fallback if `web/dist` is missing — then `/` redirects there;
- `POST /search` `{"query": "a dog in the snow", "k": 10}` — JSON results with `thumbnail_url`
  and `clip_url` (`/media/raw/...mp4#t=start,end`, the browser seeks to the moment);
- `POST /videos` (multipart `file`) — upload a video; it is cut, embedded and indexed in the
  background. `GET /videos/{video_id}` reports `queued | processing | indexing | done | failed`;
- `GET /health` — model, collection, number of points; http://localhost:8000/docs — OpenAPI.

Only `data/frames`, `data/raw` and `data/sample` are served under `/media`. If `.env` points to
a local index but you want the cloud one, run with `SVS_QDRANT_PATH=` (empty means unset).

### Working on the UI

```bash
cd web && npm run dev     # http://localhost:5173, API calls proxied to :8000
```

Keep `uvicorn` running on port 8000 next to it (`SVS_API_BASE_URL` points the proxy elsewhere).
`npm run build` writes `web/dist`, which is what the API serves; `npm run typecheck` is the
TypeScript check. See [`docs/interfaces.md`](docs/interfaces.md) for the HTTP contract.

## Search from an AI agent (MCP)

`svs.mcp_server` exposes the search as [MCP](https://modelcontextprotocol.io) tools, so an agent
can find clips for you: "find me moments where someone cooks pasta" → the agent writes English
queries, calls the tool, looks at the thumbnails and answers with a picked list and timestamps.

Tools: `search_videos(query, k, with_images)`, `search_in_video(video_id, query, k)`,
`library_info()`. Results are text (title, time range, score, play link) plus thumbnails.

Claude Code (paths are examples; use your checkout and its venv):

```bash
claude mcp add svs -- C:/path/to/repo/.venv/Scripts/python.exe -m svs.mcp_server --project-dir C:/path/to/repo
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "svs": {
      "command": "C:/path/to/repo/.venv/Scripts/python.exe",
      "args": ["-m", "svs.mcp_server", "--project-dir", "C:/path/to/repo"],
      "env": { "SVS_QDRANT_PATH": "" }
    }
  }
}
```

`--project-dir` is where `.env` lives (agent apps start servers from their own folder).
`SVS_QDRANT_PATH=""` makes it use the Qdrant server/cloud from `.env` instead of the local folder
(a local Qdrant folder can be open in one process only). Play links work while the API
(`uvicorn svs.api:app`) is running.

## Deploy (free)

The demo runs on Render's free tier (Docker, 512 MB, no torch: CLIP text encoder on ONNX) with
Qdrant Cloud; `render.yaml` describes the service. The React UI is on Cloudflare Pages and the
source videos in a private Cloudflare R2 bucket, played through signed links. See
[`docs/deployment.md`](docs/deployment.md#how-to-deploy-render-free) and
[the Pages + R2 section](docs/deployment.md#web-ui-on-cloudflare-pages-videos-in-r2).

## Configuration

All parameters live in [`src/svs/config.py`](src/svs/config.py) and are set via env vars
`SVS_<NAME>` or a `.env` file. Start from `.env.example`.

## Tests

```bash
pytest -m "not slow"   # fast, no model download (use this in CI)
pytest                 # also runs real-model tests on CPU (~30 s after the download)
ruff check . && ruff format --check .
```

Regenerate test fixtures: `python scripts/make_fixtures.py`.
