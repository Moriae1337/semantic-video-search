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
