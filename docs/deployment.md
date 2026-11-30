# Deployment: production-like, free

Goal: a public demo that works like a real service (managed databases, a hosted API and UI, CI,
reproducible data) and costs nothing. Heavy work (decoding, GPU embeddings) stays on our
machines; the cloud only stores results and answers queries.

```
 laptop with GPU (offline, once)                         cloud (free tiers, always on)
 ┌──────────────────────────────────────┐               ┌──────────────────────────────────┐
 │ MSR-VTT ─A─> segments + frames ─B─> vectors ───────────> Qdrant Cloud  (vectors+payload)│
 │                        │                    └──────────> MongoDB Atlas (videos,segments)│
 │                        └─ thumbnails ───────────────────> HF Hub dataset (thumbs, snapshot)
 └──────────────────────────────────────┘               │                                  │
                                                        │ Render: FastAPI + page + MCP     │
                                    user ── query ─────>│ ONNX CLIP text encoder -> Qdrant │
                                                        └──────────────────────────────────┘
```

| Piece | Service | Free limit | Our need |
|---|---|---|---|
| Vector DB | Qdrant Cloud | 1 node, 0.5 vCPU, 1 GB RAM, 4 GB disk | 30–120k vectors × 512 float32 ≈ 60–240 MB |
| Metadata, processing status, vector search to compare | MongoDB Atlas Free (ex-M0) | 512 MB storage, 100 ops/s | ~10k videos + ~100k segments, small docs |
| API + UI + MCP | Render free web service (Docker) | 512 MB RAM, 0.1 CPU, sleeps after 15 min | ONNX CLIP text encoder, ~313 MB RSS |
| Thumbnails + manifests | Hugging Face Hub dataset repo (private) | 100 GB private | 343 MB |
| CI | GitHub Actions | free for public repos | lint + CPU tests |
| Indexing | our GPU machine | — | once per model/config |

## Rules

- **Raw videos are never uploaded.** MSR-VTT is a research dataset that isn't ours to
  redistribute; everyone gets it with `scripts/download_dataset.py`. We publish only derived data
  (vectors, thumbnails) for the demo.
- **Secrets only in `.env` / Render secrets**, never in git: `SVS_QDRANT_URL`, `SVS_QDRANT_API_KEY`,
  `SVS_MONGO_URI`, `HF_TOKEN`.
- **Same code locally and in the cloud.** Only config changes: local Qdrant/Mongo in Docker (or
  Qdrant local mode) for development, cloud URLs for the demo.
- **Free tiers are for demos, not load.** Free clusters can pause when idle and Spaces sleep; the
  first request after a pause is slow. Check the demo URL before the defense; keep the screen
  recording (D4) as a fallback.

## Accounts (created by a person, not by scripts)

1. Qdrant Cloud: free cluster → URL + API key.
2. MongoDB Atlas: free cluster → connection string; allow the Space's and our IPs.
3. Hugging Face: a write token (laptop) and a read-only token (server); a private dataset repo.
4. Render: GitHub sign-up, a Blueprint from `render.yaml`.

## Order of work

1. C2: storage layer (Qdrant done; MongoDB metadata store next) — works locally first.
2. B3: index the dataset locally into local Qdrant + Mongo.
3. Point the same command at the cloud URLs; upload thumbnails and a Qdrant snapshot to HF Hub.
4. C3 + D3: FastAPI + Gradio, deployed as a Docker Space.
5. C1: GitHub Actions on every PR.

## How to deploy (Render, free)

Hugging Face stopped hosting Docker/Gradio Spaces on free CPU in 2026 (PRO only), so the server
runs on Render's free web service: 512 MB RAM, 0.1 CPU, sleeps after 15 min idle (the first
request after that waits ~1 min). Torch doesn't fit in 512 MB, so queries are embedded by the
CLIP text encoder exported to ONNX (fp16, 127 MB) on ONNX Runtime.

What the server holds: the ONNX model, thumbnails + manifests (343 MB archive). Both come from a
private HF dataset repo on start. Vectors stay in Qdrant Cloud. No source videos.

Once, on the GPU machine:

```bash
python scripts/export_onnx.py                           # CLIP text tower -> ONNX fp32 + fp16
python scripts/upload_assets.py --repo <user>/svs-assets  # archive + model, private repo
```

On Render (the person, not a script):

1. Sign up with GitHub; **New → Blueprint** → this repo (`render.yaml` describes the service).
2. Fill the secrets it asks for: `SVS_QDRANT_URL`, `SVS_QDRANT_API_KEY`, `HF_TOKEN` (a
   **read-only** HF token, enough to fetch the private assets). Change `SVS_ASSETS_REPO` if
   yours is different.
3. Render builds `deploy/Dockerfile` and starts it; pushes to `main` redeploy it.

Then `https://<service>.onrender.com/` is the search page, `/docs` the API, `/mcp` the MCP
endpoint for agents. Render sets `RENDER_EXTERNAL_HOSTNAME`, which the MCP host check uses.

Measured locally in the same mode (ONNX fp16, one thread, no torch/Gradio, Qdrant Cloud):

| | |
|---|---|
| process memory | ~313 MB of 512 |
| search (embed + Qdrant) | 120–160 ms on a laptop core; Render's 0.1 CPU will be slower |
| quality (B4, test gallery) | R@1 23.5 / R@5 43.5 / R@10 53.2, same as torch |
| cold start, empty disk | model + assets download, 94 s on home internet |

Protection of the free tiers: at most `SVS_SEARCH_RATE_PER_MINUTE` searches per minute for the
whole server (60 in the image; 429 above it), and the MCP endpoint accepts only its own host.
