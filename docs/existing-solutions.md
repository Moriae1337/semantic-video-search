# Review of existing solutions (D2)

What already exists for "find the moment in a video where X happens", how those systems work, and
which of their ideas we took. Nine solutions in three groups: commercial APIs, open-source
projects, research papers. Links are in [Sources](#sources).

Checked on **2026-12-01**. Prices, model versions and even licences move fast in this area, so
treat the links as the fact and the numbers as a snapshot.

**What we compare against.** Our system cuts a video into fixed 5 s segments, takes 4 frames per
segment, embeds them with `open_clip` `ViT-B-32 / laion2b_s34b_b79k` (512-d, zero-shot), averages
the frame vectors into one segment vector, stores them in Qdrant with cosine distance, and returns
timestamped segments that the UI plays with `#t=start,end`. Numbers in
[`evaluation.md`](evaluation.md), design in [`decisions.md`](decisions.md).

## Commercial products

**Twelve Labs (Marengo 3.5 / 3.0).** The closest commercial equivalent of our pipeline, with more
signals behind it. Marengo is an embedding model that "analyzes visual, audio, and text
information" — visual covers actions, objects, events, OCR and brand logos; audio covers ambient
sound, music and speech. Marengo 3.5 (128/256/512-d, no duration limit) is embeddings only: the
platform's `/search` does not support it, so you search the vectors in your own store, exactly as
we do with Qdrant; platform-side search needs Marengo 3.0. Billing is asset storage plus
"workloads" — per search call, per second of video embedded, per 1k tokens for 3.5 — with a free
tier of 10 video hours per index. Cloud only, no weights to download. (Their pricing page returns
403 to automated clients, so no dollar figures are quoted here.) *As a platform:* you create an
index, fix its model options at creation — they cannot be changed afterwards — upload videos into
it and wait for indexing; from then on it is API calls against that index, metered against a
monthly workload allowance. The Free, Plus, Pro and Enterprise plans differ in storage and
allowance, and overage is off by default below Enterprise.

**Google Vertex AI multimodal embeddings (`multimodalembedding@001`, `gemini-embedding-2`).** An
embedding API with no index attached: a drop-in replacement for our CLIP step, not for the whole
system. Video is embedded **per interval**, the same knob as our segment length — `intervalSec` at
least 4 s, default `0–120 s` at 16 s — and the price follows the density: $0.002 per embedding for
up to 15/min, $0.001 for 8/min, $0.0005 for 4/min. Vectors are 1408-d, image and text share one
space, text queries are capped at 32 tokens, and "the model doesn't consider audio content when
generating video embeddings" — like us, it sees pictures only. The newer `gemini-embedding-2` adds
audio and documents at 3072-d, billed $12.00 / 1M tokens of video input. At our density, 12
embeddings per minute, indexing the 41 h of MSR-VTT would be ~29.5k embeddings, about $59, once,
before any re-indexing. *As a platform:* there is no application at all — you enable the API in a
Google Cloud project with billing, authenticate with `gcloud`, and POST a Cloud Storage video URI
to a model endpoint that returns vectors. Storing them, searching them and the whole UI are yours
to build; quotas are per project and region.

**Microsoft Azure AI Video Indexer.** The counter-example in this review: it is *not* embedding
search at all. It runs 30+ models over a video — transcription in over 50 languages, OCR, faces,
labels, scenes and shots, observed people, topics, sentiment — and then searches those extracted
insights: "Deep search: To enhance the search experience across a video library, use the insights
extracted from the video." Nothing in the docs describes vectors. Insights carry timestamps and
confidence, so results are moment-level; presets are Basic / Standard / Advanced, and an Azure Arc
extension runs it on-prem. Better than us at anything spoken or written on screen; worse in that a
query whose words appear in no transcript or label returns nothing at all. *As a platform:* the
most finished product of the three — a web application where you upload media, choose a preset and
get a per-video insights page, with a REST API for the same operations. Your media stays in your
own Azure Storage account while insights live in Microsoft-managed storage, and the brand,
language, person and speech models can be customised per account.

## Open source

**NVIDIA AI Blueprint — Video Search and Summarization (VSS 3.3).** The maximal version of what we
built: a "GPU-accelerated reference architecture for building video analytics agents". It embeds
streams with Cosmos-Embed1 models, adds object-attribute embeddings, stores them in Elasticsearch,
lets an LLM decompose the query and pick a route, and runs a "critic" agent over the top hits. A
result carries "the source name, a description, start_time and end_time, the sensor id, a
screenshot URL, the similarity score" plus a verdict — our result shape with verification on top.
Apache-2.0, but it needs an NGC API key, two validated datacentre GPUs and a 128 GB host, and the
"Video Search" route is still alpha. Out of reach for a student project, and a good measure of what
the agentic version of this problem costs. *As a platform:* nothing is hosted for you — you deploy
the stack on your own GPUs, in "a trusted, isolated network", and call its REST services; the
workflows (search, summarisation, Q&A, alert verification) are reference apps to adapt, not a
product.

**Pixeltable.** The framework version of our pipeline: an Apache-2.0 "open-source multimodal
database you use from Python". Declare a video table, create a view with `frame_iterator` (`fps`,
`num_frames` or `keyframes_only`), call `add_embedding_index` with a CLIP model, query with
`similarity(string=query)` — ingest, index and search in a dozen lines, with `pos` and `pts` on
each frame to map a hit back to a time. It runs locally on PostgreSQL with media on local disk,
and a hosted cloud exists. It would have turned most of zones A–C into configuration, at the price
of its data model, its storage and its upgrade cycle — and of not building the pipeline ourselves,
which is what the course asks for. *As a platform:* a library rather than a service — `pip
install`, write Python, and the data lands in a local PostgreSQL with media on disk; the same
script runs against their hosted cloud if you would rather not keep the storage.

**`open_clip` + Qdrant (assemble it yourself).** What we chose. `open_clip` (MIT) exposes CLIP,
SigLIP and SigLIP2 families behind one API, including our `ViT-B-32 / laion2b_s34b_b79k` weights,
so swapping the model is two config strings; Qdrant (Apache-2.0) is "a vector similarity search
engine and vector database" with an embedded local mode and a managed cloud that has a free tier.
Nothing here is video-specific, which is the point — the video part (segmentation, frame sampling,
thumbnails, timestamps) is ours, and it is ~500 lines in
[`../src/svs/ingest/`](../src/svs/ingest/). *As a platform:* there isn't one. Two pieces of
infrastructure we run ourselves, and every product decision — what counts as a result, what the UI
shows, what a query costs — stays with us. That is both the price and the point.

A note on picking components, after two dead ends while writing this review. **Marqo**, until
recently the obvious open-source "multimodal search engine" to compare against, archived its
open-source project on 26 Nov 2026 ("Marqo's Open Source project is deprecated") and now sells an
ecommerce search platform whose docs do not mention video at all. Milvus's own "video similarity
search" tutorial is still image-to-video with ResNet-50 key frames, not text-to-video. Boring,
widely used building blocks (a model library, a vector DB) survive this kind of pivot; a single
vertical product may not.

## Research and models

**Portillo-Quintero et al. 2021, "A Straightforward Framework For Video Retrieval Using CLIP"
(arXiv 2102.12443).** Our architecture, written down as a paper: CLIP frame features averaged over
the video, cosine similarity against the text embedding, "no parameter finetuning is exercised".
MSR-VTT text-to-video: **21.4 / 41.1 / 50.4, MdR (median rank) 10** on the Full split (all 2,990
test videos) and **31.2 / 53.7 / 64.2, MdR 4** on 1k-A (1,000 candidates). It also compares frame
aggregators and picks the plain average for being as good as k-means and cheaper. This is the row
we already cite in [`evaluation.md`](evaluation.md).

**CLIP4Clip 2021 (arXiv 2104.08860).** Transfers CLIP to video retrieval end-to-end and compares
three similarity calculators: parameter-free mean pooling, sequential (LSTM or Transformer) and
tight Transformer. Fine-tuned on MSR-VTT with the Training-9K split, tested on 1k-A: mean pooling
**43.1 / 70.4 / 80.8**, the best sequential variant **44.5 / 71.4 / 81.6**. The useful result for
us is the small gap: learned temporal aggregation buys about 1.4 R@1 over an average of frame
vectors. The paper's post-pretraining on a HowTo100M subset took 8 V100 GPUs for about two weeks,
which is a fair measure of what entering this race costs. Code is released.

**LanguageBind 2023 (arXiv 2310.01852), with InternVideo2 2024 (arXiv 2403.15377) for scale.**
LanguageBind freezes the language encoder and trains video, audio, depth and infrared encoders into
its space; the video encoder is "ViT-L/14 as the video encoder" with "temporal attention layers"
added, so unlike CLIP it actually looks across frames. Zero-shot MSR-VTT text-to-video: **42.6 /
65.4 / 75.5**, and 44.8 R@1 with the huge CLIP-H/14 variant; code is MIT and the weights are on
Hugging Face (the dataset is CC-BY-NC). InternVideo2 scales the same idea to a 6B-parameter video
encoder trained on 402M entries, including a stage that used 256 A100s for 18 days, and reports a
zero-shot MSR-VTT R@1 of about **55.9** for the 6B model — we read that figure from the paper's
appendix summary and a leaderboard rather than from the printed table, and the split is not stated,
so treat it as indicative. Together they mark the ceiling of the embedding approach and show where
the remaining headroom is: temporal modelling and audio, not a bigger image encoder.

## Comparison

| Solution | Kind | Signals used | Result unit | Where it runs | Licence / cost | MSR-VTT R@1 |
|---|---|---|---|---|---|---|
| **Ours** | self-built | frames only, zero-shot CLIP | 5 s segment with timestamps | laptop CPU/GPU + Qdrant (local or free cloud) | free, open components | 23.5 (Full) |
| Twelve Labs | commercial API | visual + OCR + logos + speech/music | moment (platform search, Marengo 3.0) | SaaS only | storage + workload units; free tier 10 h/index | not published |
| Google Vertex multimodal embeddings | commercial API | visual only (no audio) | per-interval embedding, ≥4 s | SaaS; you host the index | $0.0005–$0.002 per embedding by density | not published |
| Azure AI Video Indexer | commercial API | speech, OCR, faces, labels, scenes | insight with start/end + confidence | SaaS or Arc on-prem | per indexed minute by preset | n/a (not embedding search) |
| NVIDIA VSS 3.3 | open reference arch. | video + object embeddings + VLM captions | moment with start/end, score, verdict | 2+ datacentre GPUs, NGC key | Apache-2.0 code, gated models | not published |
| Pixeltable | open framework | whatever model you index with (CLIP) | frame with `pos`/`pts` | laptop (local Postgres) or cloud | Apache-2.0 | n/a (framework) |
| `open_clip` + Qdrant | open components | whatever you build | whatever you build | anywhere | MIT / Apache-2.0 | n/a (components) |
| Portillo-Quintero 2021 | paper | frames only, zero-shot CLIP | whole video | — | CC BY 4.0 paper, code on GitHub | 21.4 (Full) |
| CLIP4Clip 2021 | paper | frames + learned aggregation, fine-tuned | whole video | — | code released | 43.1–44.5 (1k-A) |
| LanguageBind 2023 | paper + weights | video with temporal attention, +audio/depth/IR | whole video | GPU | code MIT, data CC-BY-NC | 42.6 (zero-shot) |

### MSR-VTT numbers, compared honestly

**The split decides the number.** 1k-A ranks the right clip against 1,000 candidates, Full against
all 2,990. The same zero-shot CLIP model scores 31.2 on 1k-A and 21.4 on Full. Never read the two
as one scale.

| System | Setting | Gallery / split | R@1 | R@5 | R@10 |
|---|---|---|---|---|---|
| Ours, `ViT-B-32 / laion2b_s34b_b79k` | zero-shot | Full, 2,990 clips | **23.5** | 43.5 | 53.2 |
| Ours, through the real search path | zero-shot | all 10,000 clips | 16.0 | 31.3 | 38.8 |
| Portillo-Quintero, CLIP ViT-B/32 | zero-shot | Full, 2,990 clips | 21.4 | 41.1 | 50.4 |
| Portillo-Quintero, CLIP ViT-B/32 | zero-shot | 1k-A | 31.2 | 53.7 | 64.2 |
| CLIP4Clip, mean pooling | fine-tuned (9K) | 1k-A | 43.1 | 70.4 | 80.8 |
| CLIP4Clip, seqTransf | fine-tuned (9K) | 1k-A | 44.5 | 71.4 | 81.6 |
| LanguageBind (ViT-L + temporal) | zero-shot | split not named in the paper | 42.6 | 65.4 | 75.5 |
| InternVideo2-6B | zero-shot | split not confirmed | ~55.9 | 78.3 | 85.1 |

Read it as three steps, not one ranking: zero-shot frame CLIP ≈ 21–24 on Full; fine-tuning on
MSR-VTT roughly doubles R@1 but only on the easier 1k-A gallery and only for this dataset's style
of caption; video-native pretraining at scale gets the same range *without* fine-tuning. Our own
numbers sit where the first group predicts, and [`evaluation.md`](evaluation.md) already shows
that many of our R@1 "misses" are caption ambiguity rather than wrong retrieval.

## What we took, and why

- **Zero-shot CLIP over fine-tuning.** Why: Portillo-Quintero et al. show a usable system with no
  training at all, and CLIP4Clip shows the gain is bought with a fine-tune that is specific to one
  dataset. We need a search engine for arbitrary videos, not an MSR-VTT score.
- **Mean of frame vectors per segment.** Why: CLIP4Clip measured the alternatives — a learned
  temporal aggregator beats parameter-free mean pooling by ~1.4 R@1 while adding training and
  parameters. The cheap option is nearly the whole prize.
- **Interval-based indexing, not whole-video vectors.** Why: Google's API makes the same choice,
  with `intervalSec` as the price/quality knob; Twelve Labs and VSS both return moments. The papers
  score whole videos, which is a benchmark convention, not what a user wants. Our 5 s / 4 frames
  sits at the dense end of Google's tiers because our GPU time is free.
- **Timestamped moments as the result unit.** Why: every commercial product returns start/end plus
  a score, and so should we — the UI plays `#t=start,end` instead of making the user scrub.
- **A vector database behind an interface, with HNSW.** Why: Twelve Labs 3.5, Google's API and
  VSS all separate "make embeddings" from "search embeddings". `VectorStore` in
  [`../src/svs/store.py`](../src/svs/store.py) keeps the same seam, so FAISS or a hosted index is a
  class, not a rewrite.
- **`open_clip` as the model layer.** Why: SigLIP, SigLIP2 and larger ViTs are two config strings
  away, which is our upgrade path if quality has to improve without new code — and, as Marqo's
  archived repo shows, generic components outlive vertical products.

## What we deliberately did not take

- **Audio and speech (Twelve Labs, Azure).** Why: it is a second pipeline — ASR, text embeddings,
  fusion of two score distributions — and it does not help the image-first queries we demo. It is
  also the single biggest known gap: [`evaluation.md`](evaluation.md) already names "a band
  performs a song" as a failure CLIP cannot fix. Adding Whisper + a text index later would not
  disturb the vector schema.
- **On-screen text / OCR (Azure, Twelve Labs visual option).** Why: same reason, and MSR-VTT
  captions rarely describe text on screen, so it would not show up in our metric at all.
- **Video-native temporal models (LanguageBind, InternVideo2).** Why: they are the right answer for
  motion queries, but the weights are large and GPU-bound; our target is a laptop and a free Qdrant
  tier. The `VectorStore` + `open_clip` seams mean swapping in a video encoder changes the
  embedding function and the collection name, nothing else.
- **A managed video-understanding API (Twelve Labs, Azure, Google).** Why: the course asks us to
  build the pipeline; also, usage billing on 41 h of MSR-VTT plus re-indexing during development is
  real money, and uploading data to a vendor is a decision a product team should make, not a
  default.
- **An agentic layer (VSS: query routing, LLM critic).** Why: two GPUs and an alpha-grade search
  route for a verification step we cannot evaluate. Our honest equivalent is showing the score and
  the thumbnail and letting the user judge.

## Sources

Checked 2026-12-01.

- Twelve Labs — Marengo: https://docs.twelvelabs.io/v1.3/docs/concepts/models/marengo ·
  Marengo 3.5: https://docs.twelvelabs.io/v1.3/docs/concepts/models/marengo/marengo-3-5 ·
  indexes: https://docs.twelvelabs.io/v1.3/docs/concepts/indexes ·
  plans: https://docs.twelvelabs.io/v1.3/docs/get-started/plans-and-billing/plans-allowances-and-overage
- Google — multimodal embeddings:
  https://cloud.google.com/vertex-ai/docs/generative-ai/embeddings/get-multimodal-embeddings ·
  pricing: https://cloud.google.com/model-garden/pricing
- Microsoft — Video Indexer overview:
  https://learn.microsoft.com/en-us/azure/azure-video-indexer/video-indexer-overview ·
  indexing presets:
  https://learn.microsoft.com/en-us/azure/azure-video-indexer/indexing-configuration-guide
- NVIDIA VSS — https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization ·
  https://docs.nvidia.com/vss/latest/index.html ·
  https://docs.nvidia.com/vss/latest/agent-workflow-search.html
- Pixeltable — https://github.com/pixeltable/pixeltable ·
  https://docs.pixeltable.com/howto/cookbooks/video/video-extract-frames.md ·
  https://docs.pixeltable.com/howto/cookbooks/search/search-similar-images.md
- open_clip — https://github.com/mlfoundations/open_clip · Qdrant — https://github.com/qdrant/qdrant ·
  Marqo (archived 26 Nov 2026) — https://github.com/marqo-ai/marqo ·
  Milvus video tutorial — https://milvus.io/docs/video_similarity_search.md
- Portillo-Quintero et al. 2021 — https://arxiv.org/abs/2102.12443
- CLIP4Clip — https://arxiv.org/abs/2104.08860 · code https://github.com/ArrowLuo/CLIP4Clip
- LanguageBind — https://arxiv.org/abs/2310.01852 · https://github.com/PKU-YuanGroup/LanguageBind
- InternVideo2 — https://arxiv.org/abs/2403.15377
