# Search quality (B4)

How to reproduce: `python -m svs.evaluate --gallery test` and `--gallery all`
(needs the indexed dataset, see README). Per-query results go to `data/eval/*.json`.

## Protocol

- **Queries:** the first human caption of each of the 2,990 MSR-VTT test clips.
- **Correct answer:** the clip the caption belongs to.
- **Clip score:** the best score of any of its segments (5 s, 4 frames, mean of frame vectors).
  So a clip counts as found if its best-matching moment ranks high.
- **Galleries:**
  - `test`: only the 2,990 test clips, exact search. Same setting as the "Full" split in papers.
  - `all`: all 10,000 clips through the real search path (`Searcher` → Qdrant). This is what a
    user gets; it's harder, because 7,010 extra clips compete.
- **Metrics:**
  - R@K: % of queries whose clip is in the top K;
  - MedR: median rank;
  - MRR: mean of 1/rank.

## Results (ViT-B-32 / laion2b_s34b_b79k, segment mode)

| Setting | R@1 | R@5 | R@10 | MedR | MRR |
|---|---|---|---|---|---|
| Ours, gallery `test` (2,990 clips) | **23.5** | **43.5** | **53.2** | **8** | 0.334 |
| Ours, gallery `all` (10,000 clips, real search) | 16.0 | 31.3 | 38.8 | 26 | 0.237 |
| Portillo-Quintero et al. 2021, CLIP ViT-B/32 zero-shot, MSR-VTT Full | 21.4 | 41.1 | 50.4 | 10 | — |

Reference: "A Straightforward Framework For Video Retrieval Using CLIP", arXiv 2102.12443,
Table 2 (OpenAI CLIP, mean of all frames per video).

Our zero-shot pipeline matches the published baseline and is slightly better. A likely reason
is the LAION-2B weights; segment-level max-pooling may also help. Neither has been measured
separately yet.

Speed (RTX 5070 Laptop):
- embedding 2,990 queries: ~12–18 s;
- `test`, exact numpy search: 4.7 ms/query;
- `all`, real search: 141 ms/query. Qdrant local mode does brute force in Python, which is
  the cost C4 should remove with a Qdrant server and HNSW.

## What fails and why

- **Caption ambiguity, not model errors:** "a group is dancing" ranks its clip 2,851st, but the
  top hit is "a ballroom dance class". The retrieval is semantically right; the label is one of
  many dancing clips. MSR-VTT has many near-duplicate topics, so R@1 underestimates quality.
- **Actions and audio:** "a band performs a song", "a family is having a conversation". CLIP sees
  single frames, so it can't use motion or sound. Video-native models or audio/ASR text would
  help here.
- **Strong cases:** concrete objects and scenes ("putting foundation on her face with a sponge",
  "a toy cat bathing in a toy bathtub") rank 1st.

## Next comparisons

- `frame` vs `segment` vector mode;
- larger models (ViT-L-14, SigLIP);
- all 20 captions per clip as queries;
- segment length.

## Search speed on Qdrant Cloud (first C4 numbers)

Setup: free cluster (AWS eu-central-1), 29,234 points × 512-d, same 2,990 test-caption queries,
`python scripts/bench_search.py`. Latency is measured from a laptop, so it includes the network
round trip.

| Search | p50 | p95 | R@1 | R@5 | R@10 | MedR |
|---|---|---|---|---|---|---|
| HNSW (default) | 36.4 ms | 40.3 ms | 15.3 | 29.8 | 37.0 | 31 |
| Exact (`exact=True`) | 41.0 ms | 44.9 ms | 16.0 | 31.3 | 38.8 | 26 |
| Local mode, exact (for comparison) | 141 ms | — | 16.0 | 31.3 | 38.8 | 26 |

HNSW returns 92.5% of the exact top-10 points. On video-level quality it loses 0.7 R@1.

`hnsw_ef` trade-off (500 queries, recall@10 against exact):

| hnsw_ef | 10 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| recall@10 | 58.2% | 79.0% | 88.1% | 93.7% | 97.2% |
| p50 | 34.1 ms | 34.6 ms | 34.8 ms | 34.6 ms | 35.8 ms |

What this means:
- **At 29k points the network dominates.** Exact search on the server is ~5 ms slower than
  HNSW, and the remaining ~34 ms is the round trip. HNSW only starts to matter at millions of
  points: C4 needs synthetic vectors to show that.
- **The server beats local mode 3.5×** even with the network in between (Rust vs Python brute
  force).
- **`hnsw_ef` is the speed/accuracy knob.** Higher means more candidates checked, closer to
  exact, and slower. At this size it costs almost nothing, so a high value (128–256) is the
  right default for our data.
