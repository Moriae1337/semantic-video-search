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
                                                        │ HF Space: FastAPI + Gradio (CPU) │
                                    user ── query ─────>│ CLIP text encoder -> Qdrant      │
                                                        └──────────────────────────────────┘
```

| Piece | Service | Free limit | Our need |
|---|---|---|---|
| Vector DB | Qdrant Cloud | 1 node, 0.5 vCPU, 1 GB RAM, 4 GB disk | 30–120k vectors × 512 float32 ≈ 60–240 MB |
| Metadata, processing status, vector search to compare | MongoDB Atlas Free (ex-M0) | 512 MB storage, 100 ops/s | ~10k videos + ~100k segments, small docs |
| API + UI | Hugging Face Space (Docker, CPU basic) | 2 vCPU, 16 GB RAM, sleeps when idle | CLIP text encoder on CPU, ~50 ms/query |
| Thumbnails, frames, index snapshot | Hugging Face Hub dataset repo | 100 GB private | ~3 GB |
| CI | GitHub Actions | free for public repos | lint + CPU tests |
| Indexing | our GPU machine | — | once per model/config |

## Rules

- **Raw videos are never uploaded.** MSR-VTT is a research dataset that isn't ours to
  redistribute; everyone gets it with `scripts/download_dataset.py`. We publish only derived data
  (vectors, thumbnails) for the demo.
- **Secrets only in `.env` / Space secrets**, never in git: `SVS_QDRANT_URL`, `SVS_QDRANT_API_KEY`,
  `SVS_MONGO_URI`, `HF_TOKEN`.
- **Same code locally and in the cloud.** Only config changes: local Qdrant/Mongo in Docker (or
  Qdrant local mode) for development, cloud URLs for the demo.
- **Free tiers are for demos, not load.** Free clusters can pause when idle and Spaces sleep; the
  first request after a pause is slow. Check the demo URL before the defense; keep the screen
  recording (D4) as a fallback.

## Accounts (created by a person, not by scripts)

1. Qdrant Cloud: free cluster → URL + API key.
2. MongoDB Atlas: free cluster → connection string; allow the Space's and our IPs.
3. Hugging Face: write token; a dataset repo (private) and a Space (Docker SDK).

## Order of work

1. C2: storage layer (Qdrant done; MongoDB metadata store next) — works locally first.
2. B3: index the dataset locally into local Qdrant + Mongo.
3. Point the same command at the cloud URLs; upload thumbnails and a Qdrant snapshot to HF Hub.
4. C3 + D3: FastAPI + Gradio, deployed as a Docker Space.
5. C1: GitHub Actions on every PR.
