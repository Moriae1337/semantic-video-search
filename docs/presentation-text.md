# What to say (D5)

The spoken script for [`presentation.html`](presentation.html), slide by slide. The demo wording
is not repeated here — it lives in [`demo-script.md`](demo-script.md) and takes slide 14.

**Length.** The per-slide budgets below add up to **~12 minutes of talking plus the 4-minute
demo — about 16 minutes.** If your slot is 10: drop slides 3, 5, 10 and 12, cut slide 4 to the
split warning alone, and run three demo queries in two minutes. That lands near 10:30, which is
what rehearsing with the **T** timer in the deck is for.

**Who speaks.** Per the working agreement each zone owner presents their own zone. Hand over by
naming the next person — "…and A will tell you where the data comes from" — never in silence.

| Slides | Speaker | Topic |
|---|---|---|
| 1–5, 14–16 | **D** | problem, landscape, demo, conclusions |
| 6–7 | **A** | dataset and the big data aspect |
| 8, 11, 13 | **B** | model, quality, failures |
| 9–10, 12 | **C** | architecture, system, speed |

Read it out loud once before the defense. Anything you stumble over, rewrite in your own words —
a sentence you cannot say naturally is worse than a worse sentence you can.

---

## 1 · Find the moment, not the file — *D, 0:30*

"Good afternoon. Our project is semantic video search.

The one-line version: you type a sentence, and you get back the five seconds of video where that
thing happens. Not a list of files to open — the moment, with a timestamp and a play button.

I'll cover the problem and what already exists, then A, B and C will take the data, the model and
the system, and we'll finish with a live demo."

## 2 · Video is the one large data type you cannot grep — *D, 1:00*

"Here's the problem in one sentence: video is the one large data type you cannot grep.

A 40-hour archive gives a computer a file name, a duration and a thumbnail. Everything that is
actually in it — what happens, when, for how long — exists only as pixels.

So searching video today means searching metadata that somebody typed by hand. Titles, tags,
maybe a transcript. That works exactly as far as that person's foresight went, and no further.
Nobody tags 'a dog running on the beach' in a holiday clip, so nobody ever finds it again.

Which leaves two bad options: watch everything, which doesn't scale past one person-afternoon, or
guess file names, which fails for anything inside a long recording.

What we want instead is on the right: one sentence in, ranked moments out. A video, a time range,
a score, a thumbnail, and a player that starts at the right second. No tags, no labelling pass, no
model trained on your footage."

## 3 · The owner of an unlabelled archive — *D, 0:45*

"Who is this for? Not YouTube, and not a broadcaster with a captioning department. One level
below: an editor with years of b-roll, a lab with recorded sessions, a department with four
semesters of lectures. Large enough to be unusable, small enough that nobody funds a metadata
team.

Five use cases, and they share one thing: the query describes what is on screen, the answer is a
moment, and nobody labelled anything beforehand.

That last part is the real constraint. Our user never labelled their footage and never will — so
whatever we build has to work zero-shot, on arbitrary video, on one machine. Every design
decision after this slide follows from that sentence."

## 4 · Nine solutions, three kinds — *D, 1:00*

"We reviewed nine solutions: three commercial products, three open-source projects, three papers.

The commercial ones are ahead of us on signals. Twelve Labs embeds visual, speech and music.
Azure Video Indexer isn't even embedding search — it runs thirty models and searches the
extracted insights, which makes it better than us at anything spoken, and useless for a query
nobody wrote down.

The papers are where our numbers come from. Portillo-Quintero 2021 is literally our architecture
written down: CLIP frames, averaged, cosine similarity, no fine-tuning.

One honest warning about this column. CLIP4Clip's 43.1 and our 23.5 are not comparable. They
measured on a thousand candidate clips, we measured against all 2,990. The *same* zero-shot model
scores 31.2 on the easy split and 21.4 on the hard one. The split decides the number — we'll come
back to this when B shows the results."

## 5 · What we took, and what we refused — *D, 0:45*

"From that review, this is what we took.

Zero-shot CLIP, because Portillo-Quintero shows it already works without training. Mean of frame
vectors, because CLIP4Clip measured the alternative and a learned temporal model buys about 1.4
R@1 for a whole training run. Timestamped moments, because every commercial product returns
start and end — the papers score whole videos, which is a benchmark convention, not a product.

And what we refused, which matters more. No audio, no OCR, no fine-tuning on the benchmark, no
managed API, no agentic layer. Each of those is a decision with a reason, not an omission — and
audio is the one we'd add first.

A, over to you for the data."

## 6 · MSR-VTT — *A, 0:45*

"We work on MSR-VTT: ten thousand YouTube clips, about 41 hours, 6.5 gigabytes.

We chose it for one reason above all: every clip comes with twenty human captions. That gives us
ground truth for free — the query is a caption, the correct answer is the clip it came from. No
labelling work of ours, and our numbers can sit next to published ones.

It downloads with one script, streamed straight out of the remote archive with range requests, so
there's never a 6.5 GB zip on disk, and re-running skips what's already there.

One thing we never do: re-upload the videos. It's a research dataset, not ours to redistribute.
Everyone runs the script; the public demo serves only what we derived — vectors and thumbnails."

## 7 · Four aspects, four numbers — *A, 1:00*

"Why this is a big data problem, in four numbers.

**Volume.** 41 hours in, 60 megabytes of vectors out. That asymmetry is the whole architecture:
the input is heavy and inert, read once; the output is small and hot, read on every query. Heavy
work happens offline on our machines, and the always-on service holds only the small part.

**Unstructured.** There is no schema here. No rows, no fields — not even a reliable duration until
you decode the file. So the pipeline manufactures the structure it then searches: video, into
five-second segments, into four frames each, into one vector. None of this is a SQL query.

**Parallelism.** Decoding is CPU-bound, embedding is GPU-bound, so they are deliberately separate
stages. Ingestion runs one video per process across all cores — 7.2 hours of video cut in 36
seconds. And it's fault-tolerant: the manifest is written last and atomically, so a crash costs
the one video in flight, never the run.

**Vector index.** 36 milliseconds per query on the cloud index, network included, returning 92.5%
of what exact search would return.

B, the model."

## 8 · One vector space — *B, 1:00*

"The core idea is one vector space for both pictures and sentences.

We use open_clip with ViT-B/32 trained on LAION-2B. Every frame becomes 512 numbers; every query
becomes 512 numbers in the same space; similarity is a cosine. Because it's one library behind one
interface, switching to SigLIP or a larger model is two strings in a config file.

Each segment is five seconds, four frames, taken at the centres of four sub-intervals so a frame
never lands on a cut. The segment vector is the mean of its frame vectors.

That mean is the part people ask about, so let me defend it. CLIP4Clip compared parameter-free
mean pooling against a learned temporal transformer on the same data: 43.1 against 44.5. The
learned version costs a fine-tune and a training budget and buys 1.4 points. We took the cheap
option on purpose.

And we do not fine-tune at all. Fine-tuning on MSR-VTT would buy us R@1 on MSR-VTT and nothing on
a user's own footage — and the whole premise is footage nobody labelled."

## 9 · Two lanes — *C, 1:00*

"Here's the system. Two lanes.

The top lane runs once per video, offline. Files go in; they're cut into segments and frames by N
CPU processes; the frames go through the CLIP image tower on the GPU in batches of 512; the
vectors land in Qdrant with a payload — video id, start, end, thumbnail path.

The bottom lane runs on every query, and it's deliberately cheap. The text goes through the CLIP
text tower into the same space, Qdrant finds the nearest segments with HNSW, and you get moments
with timestamps back.

The two lanes meet only at the index. That's what lets the expensive half happen on a laptop with
a GPU, once, while the public demo runs on a free server with no torch installed at all — just an
ONNX text encoder.

Two seams are worth naming. VectorStore is a protocol, so swapping Qdrant for FAISS is a class,
not a rewrite. And open_clip means a new encoder is a config change."

## 10 · Four front doors — *C, 0:45*

"One process, four ways in.

The web UI — search, thumbnails, scores, timestamps; a hit opens a player under its row and stops
at the end of the segment. Upload, which takes a file, returns immediately, and processes it in a
background worker: cut, embed, upsert. A REST API with OpenAPI docs, plus a Gradio page for a
machine with no Node toolchain. And MCP, so an AI agent can use the same search as a tool.

One detail we're happy with: we never cut clips. Playback is the source video plus a media
fragment — hash-t, start, end — served over HTTP range requests. No FFmpeg per request, no clip
storage, and the browser seeks to the exact second.

B, the numbers."

## 11 · Quality — *B, 1:00*

"Quality, measured properly.

The protocol: query is the first human caption of each of the 2,990 test clips, the correct
answer is the clip it belongs to, and a clip scores as its best segment. One command reproduces
this.

Our zero-shot pipeline gets 23.5 R@1 on the full test split, against 21.4 for the published CLIP
baseline. So: slightly ahead, with no training, probably because of the LAION weights.

Now the honest row — the second one. 16.0. That's the same system searching all ten thousand
clips through the real search path, which is what a user actually faces. It's lower because seven
thousand extra clips are competing, and it's the number we'd defend as true.

And compare the galleries, not the numbers. CLIP4Clip's 43.1 is fine-tuned on this dataset and
measured against a thousand candidates. Those are two different advantages stacked on top of each
other."

## 12 · Where the time goes — *C, 0:45*

"Speed, on three stages.

Cutting video is not the bottleneck: 7.2 hours in 36 seconds on 8 CPU workers. Embedding is —
77 frames per second on a laptop CPU, which is why the full index is built on the GPU machine.

Search: 36 milliseconds at the median on Qdrant Cloud, network round trip included.

And an honest note on that table. At 29,000 points HNSW only beats exact search by 5 milliseconds,
because the network dominates. The approximate index is insurance for a scale we haven't reached
yet — the curve on millions of vectors is a benchmark we still owe, and so is the speedup-against
-cores chart for ingestion. We'd rather say that than show you a chart we didn't run."

## 13 · Three failure modes — *B, 0:45*

"What fails, and why.

It cannot hear. 'A band performs a song' returns pictures of bands, and they look right — but we
cannot tell you whether any music is playing in them, because the model only ever saw frames.
That's our biggest gap, it's first on the next list, and you'll see it live in a minute.

It binds concepts loosely. When a query has no match in the library, CLIP returns the nearest
thing rather than nothing — so a question with no answer still looks answered. The score is the
only warning you get, which is why we show it.

And R@1 punishes near-duplicates: one caption, 'a group is dancing', ranks its own clip 2,851st,
and the top hit is a ballroom dance class. The retrieval is right; the benchmark is strict.

This is why the interface shows a score and a thumbnail and lets you judge, instead of claiming
an answer."

## 14 · Demo — *D, 4:00*

Follow [`demo-script.md`](demo-script.md). Opening line:

"Everything you've heard is running right now on ten thousand clips — 41 hours — that nobody
described. Four queries that work, one that doesn't, and I'll tell you why."

## 15 · What the project shows — *D, 0:45*

"Four conclusions.

Zero-shot retrieval is enough to be useful: 23.5 R@1 with no training, slightly ahead of the
published baseline, on footage nobody labelled.

The moment is the right unit. Indexing segments rather than files is what makes a hit inside a
two-hour recording as findable as a ten-second clip.

Generic components beat vertical products. While we were writing the review, Marqo archived its
open-source search engine. open_clip and Qdrant didn't go anywhere. Boring infrastructure
survives.

And the big data part is real: unstructured input, a pipeline that manufactures structure,
parallel CPU ingestion and an approximate index.

Next, in order: audio through Whisper as a second index; the two benchmarks we owe; a
video-native encoder behind the same seam; and scene-based segmentation instead of fixed five
seconds."

## 16 · Thank you — *all, Q&A*

"Thank you. The demo is still open if you'd like to try a query of your own."

---

## Questions we expect

- **"Why not fine-tune? You'd get double the R@1."** On MSR-VTT, yes. On a user's own archive,
  no — a fine-tune learns this dataset's caption style. Our product requirement is arbitrary
  unlabelled footage, so zero-shot isn't a shortcut, it's the spec. CLIP4Clip also shows most of
  the gain comes from the dataset-specific fine-tune, not from the architecture.
- **"Why CLIP and not a video model like InternVideo2?"** Because of the machine. The 6B model was
  trained on 256 A100s for 18 days and needs a datacentre GPU to serve. Our target is a laptop and
  a free cloud tier. The seam is there: swapping the encoder changes an embedding function and a
  collection name, nothing else.
- **"Is 23.5% not very low?"** Two things. R@1 means the exact clip the caption came from was
  ranked first out of 2,990 — and MSR-VTT has dozens of near-identical clips, so a semantically
  perfect hit often counts as a miss. R@10 is 53%, and in practice people look at a grid of
  results, not at one.
- **"Why Qdrant and not FAISS / pgvector / Elasticsearch?"** Payload filtering, an embedded mode
  with no server for development, a free cloud tier, and HNSW out of the box. And it's behind a
  protocol, so the comparison is a class away if we want it.
- **"Where is the big data? 41 hours isn't much."** The volume is the input, not the index: 10,000
  files, no schema, decoded and embedded into 117,000 frames. The architecture is what scales —
  parallel CPU ingestion, a separate GPU stage, an approximate index — and our honest position is
  that we've proved it works at 29,000 vectors and not yet at millions.
- **"What happens with audio or speech?"** Nothing today, by design. Adding Whisper transcripts as
  a second index and fusing the scores is the first item on the next list; the vector schema
  wouldn't change.
- **"What does it cost to run?"** Nothing so far. Free Qdrant Cloud tier, a free Render instance
  with an ONNX text encoder instead of torch, and our own GPU for the one-off indexing.
