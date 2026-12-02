# What to say (D5)

The spoken script for [`presentation.html`](presentation.html), slide by slide. The demo wording
is not repeated here — it lives in [`demo-script.md`](demo-script.md) and takes slide 19.

**Length.** The per-slide budgets below add up to **~16:30 of talking plus the 4-minute
demo — about 20 minutes.** If your slot is 15: drop slides 3, 5, 12 and 14. If it is 10: also
drop slide 15, cut slide 4 to its last line, and run three demo queries in two minutes. That
lands near 10:30, which is what rehearsing with the **T** timer in the deck is for. Never drop
8, 9, 16 or 17: they are the big data part of the course.

**Who speaks.** Per the working agreement each zone owner presents their own zone. Hand over by
naming the next person — "…and A will tell you where the data comes from" — never in silence.

| Slides | Speaker | Topic |
|---|---|---|
| 1–5, 19–21 | **D** | problem, landscape, demo, conclusions |
| 6–9 | **A** | dataset, the big data aspect, Spark pipeline, scaling |
| 10, 13–14, 18 | **B** | model, quality, model comparison, failures |
| 11–12, 15–17 | **C** | architecture, system, speed, exact kNN, search at scale |

Read it out loud once before the defense. Anything you stumble over, rewrite in your own words —
a sentence you cannot say naturally is worse than a worse sentence you can.

---

## 1 · Semantic Video Search — *D, 0:30*

"Good afternoon. Our project is semantic video search.

The one-line version: you type a sentence, and you get back the five seconds of video where that
thing happens. Not a list of files to open — the moment, with a timestamp and a play button.

I'll cover the problem and what already exists, then A, B and C will take the data, the model and
the system, and we'll finish with a live demo."

## 2 · You can't search video by what's in it — *D, 1:00*

"The problem first.

To a computer, a video file is a name, a duration and a thumbnail. What actually happens on
screen is just pixels.

So searching video today means searching titles, descriptions and tags that someone typed by
hand. What nobody described can't be found. Nobody tags 'a dog running on the beach' in a
holiday video, so that moment is lost.

The other options are to watch everything, which doesn't scale, or to guess file names, which
doesn't help for a moment inside a long recording.

What we do is on the right. You type a query, and you get back a ranked list of five-second clips:
the video, the timestamp, a similarity score and a thumbnail. Nobody labels anything by hand, and
the model is not trained on your videos."

## 3 · Who needs this — *D, 0:45*

"Who is this for? People with tens of hours of video that nobody described, and nobody to label
it.

A video editor looking for 'sunset over the sea' in years of b-roll gets five-second clips that
play from the right second. A research lab looking for the moment a participant picks up the
phone gets a time range, not a two-hour recording. And anyone with an archive can check whether
there is any snow footage at all from thumbnails, instead of watching it all.

In all three, the query describes what is on screen."

## 4 · What already exists — *D, 1:00*

"We reviewed nine solutions: three commercial products, three open-source projects, three papers.

The commercial ones see more than we do. Twelve Labs also uses speech and music. Azure Video
Indexer doesn't do vector search at all: it runs many models and searches the labels they
produce, so it is better than us at anything spoken, and finds nothing that nobody said out loud.

The papers are where our numbers come from. Portillo-Quintero 2021 is our approach written down:
CLIP frames, averaged, cosine similarity, no fine-tuning.

A warning about the last column. CLIP4Clip's 43.1 and our 23.5 can't be compared: they measured
against a thousand candidate clips, we measured against all 2,990. The same zero-shot model
scores 31.2 on the easier split and 21.4 on ours. B will come back to this with the results.

So, the line under the table: commercial services return moments but are closed and paid; papers
are open but return whole videos. We build open search over moments."

## 5 · What we took from the review, and what we didn't — *D, 0:45*

"From that review, this is what we took.

Zero-shot CLIP, because Portillo-Quintero showed it works with no training. Averaging the frame
vectors, because CLIP4Clip's trained alternative adds only about 1.4 points of R@1 and needs a
training run. Clips with a start and an end, because Twelve Labs and Azure Video Indexer
also return a moment, not the whole file. And the vector database kept separate from the model, so the model can change without
touching search.

What we didn't take. Audio and on-screen text: that is a separate pipeline we did not build, and
it is our main gap. Fine-tuning on MSR-VTT: it helps on this dataset, not on someone else's
archive. Large video models: better at motion, but they need far more compute than we
have. And hosted cloud services:
closed, paid, and we had to build the pipeline ourselves.

A, over to you for the data."

## 6 · MSR-VTT — *A, 0:45*

"We work on MSR-VTT: ten thousand YouTube clips, about 41 hours, 6.5 gigabytes.

People wrote twenty captions for every clip. A caption is the query and its clip is the correct
answer, so we can measure quality without labelling anything ourselves. It is a well-known
benchmark, so our numbers can be compared with published ones.

We download it from Hugging Face with our script. The archive is read in parts over the network,
so the 6.5 gigabyte zip never has to be stored on disk.

We don't publish the videos: it is a research dataset and we have no right to redistribute it.
Everyone downloads it themselves. The demo keeps a copy in private storage and shows only the
clips it found, through links that work for one hour."

## 7 · Four aspects, four numbers — *A, 1:00*

"Why this is a big data problem, in four numbers.

**Volume.** 41 hours in, 60 megabytes of vectors out. That asymmetry is the whole architecture:
the input is heavy and inert, read once; the output is small and hot, read on every query. Heavy
work happens offline on our machines, and the always-on service holds only the small part.

**Unstructured.** There is no schema here. No rows, no fields — not even a reliable duration until
you decode the file. So the pipeline manufactures the structure it then searches: video, into
five-second segments, into four frames each, into one vector. None of this is a SQL query.

**Parallelism.** Decoding is CPU-bound, embedding is GPU-bound, so they are deliberately separate
stages. Decoding runs as Spark tasks across all cores — 8.1 hours of video in 37 seconds on 16
cores, 789 times realtime. And it's fault-tolerant: the manifest is written last and atomically, so a crash costs
the one video in flight, never the run.

**Vector index.** 36 milliseconds per query on the cloud index, network included, returning 92.5%
of what exact search would return.

Now, how that pipeline runs."

## 8 · The pipeline is a Spark job — *A, 1:00*

"How it actually runs: as an Apache Spark job.

Top row, left to right. Spark gets a list of ten thousand file paths, not the files. Decoding is a
map over partitions — eight tasks per core, so a slow video doesn't hold a whole core hostage. The
result goes to a data lake: Parquet, one row per video, segments and frames nested inside it.

The second map explodes those segments and runs CLIP on the GPU — only two partitions, because
there is one GPU, and that's the point of splitting the stages. Vectors go back to the lake, and
the sink writes them into Qdrant in parallel.

Second row: new files. Drop an mp4 into the inbox, and Structured Streaming picks it up and pushes
it through the same map stages. The checkpoint remembers what was done, so a restart doesn't index
anything twice.

Bottom row: because everything lands in Parquet, Spark SQL can answer questions about the archive
— by category, by duration, by resolution — and the exact kNN on the right is the next-but-one
slide.

What did 10,000 videos cost? 11 minutes end to end on one machine: 186 seconds of
decoding on 16 cores, 316 seconds of CLIP on the GPU."

## 9 · Scaling with cores — *A, 1:00*

"And what do more cores buy? We measured it on two thousand videos, eight hours of footage.

The green line is the one that matters: one core does 147 times realtime, sixteen cores do 789.
That's 5.4 times faster — not 16, and here is why, in three findings.

One: where the data lives. The orange line is the same videos read from the Windows disk through
the WSL bridge — almost twice as slow on one core. In big data you move the computation to the
data; this is that rule, measured on a laptop.

Two: FFmpeg has its own threads. With them on, the purple line, one core looks fast — but then
sixteen tasks fight over the same cores. One decoder thread per task, and Spark does all the
scheduling: that's the green line.

Three: Amdahl. Fitting the curve says 87 percent of the work is parallel, so the ceiling on this
machine is 7.7 times. The rest is the driver, scheduling and writing Parquet.

And Spark itself costs nothing here — from two cores up it is within two percent of a plain Python
process pool on the same work. B, the model."

## 10 · One vector space — *B, 1:00*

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

## 11 · Two lanes — *C, 1:00*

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

## 12 · Four front doors — *C, 0:45*

"One process, four ways in.

The web UI — search, thumbnails, scores, timestamps; a hit opens a player under its row and stops
at the end of the segment. Upload, which takes a file, returns immediately, and processes it in a
background worker: cut, embed, upsert. A REST API with OpenAPI docs, plus a Gradio page for a
machine with no Node toolchain. And MCP, so an AI agent can use the same search as a tool.

One detail we're happy with: we never cut clips. Playback is the source video plus a media
fragment — hash-t, start, end — served over HTTP range requests. No FFmpeg per request, no clip
storage, and the browser seeks to the exact second.

B, the numbers."

## 13 · Quality — *B, 1:00*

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

## 14 · A bigger model finds more — *B, 0:45*

"Is ViT-B-32 the right model? We tested three more on exactly the same frames: Spark re-ran only
the GPU stage over the lake, so no video was decoded again.

ViT-L-14 is the best: 27.7 R@1 against our 23.5, and 58 percent in the top ten. But it took 27
minutes of GPU to index the archive, eight times longer than ViT-B-32, and its vectors are half
again as large. ViT-B-16 and SigLIP sit in between.

So for the demo we keep ViT-B-32. For a big archive on a GPU server, ViT-L-14 is worth it, and
switching is a config change."

## 15 · Where the time goes — *C, 0:45*

"Speed, on three stages.

Cutting video is not the bottleneck: all 41 hours in 186 seconds on 16 Spark cores, with not one
failed video. Embedding is — 370 frames per second on the laptop GPU, five minutes for the whole
archive, and only 77 per second on a CPU, which is why it's a separate stage.

Search: 36 milliseconds at the median on Qdrant Cloud, network round trip included.

And an honest note on that table. At 29,000 points HNSW only beats exact search by 5 milliseconds,
because the network dominates. The approximate index is insurance for a scale we haven't reached
yet — and the next two slides check it at a bigger scale."

## 16 · Exact kNN as MapReduce — *C, 0:45*

"One more Spark job, and it checks the index.

HNSW is approximate — so how do you know what it misses? You need the exact answer. Spark computes
it as MapReduce: each partition multiplies its vectors by all the queries at once and keeps a local
top ten; reduceByKey merges those lists into the global top ten. Only ten hits per query ever
cross the network.

On our 29,234 real vectors that's 7.00 milliseconds per query, amortised over a batch of 500. We
then grew the gallery 31 times with perturbed copies — 906,254 vectors — and it took 418.9
milliseconds per query — 31 times the vectors at a smaller batch. And on the real vectors
it returned exactly the same top ten as Qdrant's own exact search for all 500 queries, so the
MapReduce is correct. It scales with partitions, and it's how recall is measured — the 92.5% you saw for
HNSW is exactly this comparison.

It is not a replacement for HNSW: Spark answers a batch, HNSW answers one person in 36
milliseconds. Different jobs, both needed."

## 17 · Search at scale — *C, 0:45*

"Last question about scale: what happens to search when the index grows? We loaded the index
into a local Qdrant server at four sizes, from 29 thousand to 906 thousand vectors, with Spark
writing from 16 partitions at once.

Exact search grows with the index: 2.5 milliseconds at 29 thousand, 80 at 906 thousand. That is
linear, and at millions it is too slow for a search box. HNSW stays at 2 to 3 milliseconds at
every size.

The price is recall. On our real vectors HNSW finds 99 percent of the exact top ten. At 906
thousand it is 85, because every clip there has 30 almost identical copies, a deliberately hard
case. And int8 quantization keeps the same recall with four times less memory."

## 18 · Three failure modes — *B, 0:45*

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

## 19 · Demo — *D, 4:00*

Follow [`demo-script.md`](demo-script.md). Opening line:

"Everything you've heard is running right now on ten thousand clips — 41 hours — that nobody
described. Four queries that work, one that doesn't, and I'll tell you why."

## 20 · What the project shows — *D, 0:45*

"Four conclusions.

Zero-shot retrieval is enough to be useful: 23.5 R@1 with no training, slightly ahead of the
published baseline, on footage nobody labelled.

The moment is the right unit. Indexing segments rather than files is what makes a hit inside a
two-hour recording as findable as a ten-second clip.

Generic components beat vertical products. While we were writing the review, Marqo archived its
open-source search engine. open_clip and Qdrant didn't go anywhere. Boring infrastructure
survives.

And the big data part is real: a Spark pipeline that turns unstructured video into a Parquet
lake, streaming for new files, 5.4 times faster on 16 cores with the ceiling explained, and exact
kNN as MapReduce to check the approximate index.

Next, in order: audio through Whisper as a second index; the same Spark job on a real cluster
and ViT-L-14 on a GPU server; a
video-native encoder behind the same seam; and scene-based segmentation instead of fixed five
seconds."

## 21 · Thank you — *all, Q&A*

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
  files, 6.3 GB, no schema, decoded and embedded into 117,000 frames. What we show is the method:
  a Spark job over a Parquet lake, streaming ingestion, a measured scaling curve with Amdahl's
  ceiling, and exact kNN as MapReduce at ⟨N1⟩ vectors. The same code runs on a cluster by
  changing `--master`; we've measured one machine, and we say so.
- **"Why Spark for 41 hours? A process pool does the same."** On one machine, yes — and we measured
  it: within 2% from two cores up. What Spark adds is what a pool doesn't have: partitioned
  datasets on disk, the same code on a cluster, streaming with checkpoints, SQL over the results,
  and a shuffle for the kNN reduce. The pool is the baseline that proves Spark costs nothing here.
- **"Why not a real cluster?"** No cluster to rent for free. Local mode runs the same driver,
  tasks and shuffle as a cluster; what it cannot show is network I/O between nodes — which is the
  next step, not something we claim.
- **"What happens with audio or speech?"** Nothing today, by design. Adding Whisper transcripts as
  a second index and fusing the scores is the first item on the next list; the vector schema
  wouldn't change.
- **"What does it cost to run?"** Nothing so far. Free Qdrant Cloud tier, a free Render instance
  with an ONNX text encoder instead of torch, and our own GPU for the one-off indexing.
