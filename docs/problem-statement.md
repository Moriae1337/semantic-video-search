# Problem statement and use cases (D1)

What we are building, for whom, why it is a big data problem, and what we are deliberately
leaving out. Stage 1 of the presentation; the landscape around it is in
[`existing-solutions.md`](existing-solutions.md).

## The problem

**Video is the one large data type you cannot grep.** A 40-hour archive gives a computer a file
name, a duration and a thumbnail. Everything that is actually in it — what happens, when, and for
how long — exists only as pixels. So "search" over video today is search over metadata somebody
typed by hand: titles, tags, descriptions, maybe a transcript. It works exactly as far as
somebody's foresight went and no further. Nobody tags "a dog running on the beach" in a holiday
clip, so nobody can find it again.

Two bad options remain. Watch it all, which does not scale past one person-afternoon. Or guess
file names, which fails for anything inside a long recording.

**What we want instead.** One sentence in, a ranked list of *moments* out: this video, from 01:35
to 01:40, with a similarity score, a thumbnail and a play button that starts there. No tags, no
labelling pass, no model trained on our footage. It should answer in well under a second over an
archive nobody has ever described in words.

The idea that makes it possible is not ours — a joint image-and-text embedding space (CLIP and its
descendants) puts a sentence and a picture into one 512-dimensional space, so "similar" becomes a
cosine distance. What is ours is everything around it: cutting video into searchable units, doing
it for tens of hours on a laptop, and answering a query over the resulting vectors in milliseconds.

## Who it is for

**Primary: the owner of an unlabelled video archive measured in tens of hours.** Not YouTube, not a
TV broadcaster with a captioning department — everyone below them, where the footage is large
enough to be unusable and small enough that nobody funds a metadata team. An editor with years of
raw b-roll. A lab with recorded sessions. A department with four semesters of lectures. A family
with a decade of phone video.

What they have in common, and what sets the requirements:

- **They did not label anything, and never will.** So the system has to work zero-shot, on arbitrary
  footage, with no training step. This is the single biggest constraint on the design.
- **They know what they are looking for, in words, not in file names.** The query is a description
  of content, sometimes vague, usually never written down anywhere before.
- **They want the moment, not the file.** Returning a 40-minute video that "contains" the answer
  hands the scrubbing straight back to the person who asked.
- **They run on one machine.** A laptop, maybe with a GPU. Nothing in the design may assume a
  cluster or a monthly cloud bill.

**Secondary: whoever maintains the archive.** They add new material and need it searchable without
a re-index of everything, which is why `POST /videos` processes one file in the background and
reports its status.

## Use cases

1. **Find a shot to cut into an edit.** An editor types *"a dog running on the beach"* and gets 5 s
   segments ranked by similarity, each with a thumbnail, a score and timestamps; clicking one plays
   the source video from exactly that second. *Today:* opening clips one at a time and guessing from
   file names.

2. **Locate a moment inside one long recording.** A two-hour lecture, a stream, a game VOD: the
   query is *"the slide with the architecture diagram"* and the answer is a start and an end, not
   the lecture. The result unit is a segment, so a hit inside a long file is as findable as a short
   clip. *Today:* scrubbing, or hoping somebody wrote timestamps in the description.

3. **Does this appear anywhere in the archive at all?** A yes/no question with evidence — *"a person
   on a motorcycle"* across every indexed video, returning the best matches and their scores
   instead of a watch-through. The score and thumbnail let the person decide; the system never
   claims certainty. *Today:* a full review, or an assumption.

4. **Make a new upload searchable in the same session.** Drop a file into the UI, watch it go
   `queued → processing → indexing → done`, then query it alongside everything already indexed. Only
   the new file is processed; the rest of the index is untouched. *Today:* a full re-index, or a
   manual note that the file exists.

5. **Mine an unlabelled corpus for examples.** Someone building a dataset describes what they need
   and gets timestamped candidates to accept or reject. This is not hypothetical — it is exactly
   what our own evaluation does with 2,990 MSR-VTT captions ([`evaluation.md`](evaluation.md)), so
   the same mechanism answers a person's query and measures our quality.

What these five share: the query is a description of visible content, the answer is a timestamped
moment, and nobody labelled anything beforehand. Where a use case needs words that were *spoken* or
*written on screen*, we are the wrong tool — see the scope section.

## Why this is a big data problem

Four aspects, with the numbers the pipeline actually produced on MSR-VTT (10,000 clips, ~41 h,
20 captions each — see [`decisions.md`](decisions.md)).

| Aspect | What it means here | Number |
|---|---|---|
| Volume | raw video in, derived data out | ~41 h, ~6.5 GB raw → 29,234 segments |
| Frames | the unit the model actually sees | 4 per segment ≈ 117k images embedded |
| Vectors | what search runs over | 29,234 × 512 float32 ≈ 60 MB |
| Query latency | full index, Qdrant Cloud, HNSW | 36.4 ms p50 / 40.3 ms p95 |

**Volume.** 41 hours is not a record, but it is already far more than anyone will sit through, and
it is the shape of the problem that matters: the input is heavy and inert (gigabytes of pixels,
read once) while the output is light and hot (60 MB of vectors, read on every query). The
whole architecture follows from that asymmetry — heavy work happens once, offline, on our machines;
the always-on service holds only the small derived part. Epic A targets 50+ hours.

**Unstructured data.** There is no schema to query. A video has no rows, no fields, no text — not
even a reliable duration until you decode it. The pipeline *manufactures* structure: video → fixed
5 s segments → 4 frames at sub-interval centres → one 512-d vector per segment, kept next to a
payload of ids and timestamps. After that, "meaning" is a direction in a vector space and "relevant"
is a cosine distance. No step of this is expressible as a SQL query, and that is the point: we
built the structure that was missing, rather than searching the structure somebody else typed.

**Parallelism.** Two stages with two different bottlenecks, split on purpose. Decoding and JPEG
encoding are CPU-bound, so ingestion runs `ProcessPoolExecutor` with one video per task
(`SVS_NUM_WORKERS`) and uses every core; embedding is GPU-bound, so indexing reads finished
manifests and pushes chunks of 512 segments through the model in full batches. Keeping them
separate means the GPU never waits on a decoder, and either stage can be re-run alone. Fault
tolerance is part of the same design: a manifest is written last and atomically, so a crash costs
the one video in flight, never the run, and re-running skips what is done. The speedup-against-cores
chart (A4) is now measured on Apache Spark: 5.4× on 16 cores, 789× realtime, with Amdahl's
ceiling fitted — see [`spark.md`](spark.md#measurements).

**Vector index.** Nearest-neighbour search is the part that has to stay fast as the archive grows.
Brute force in Python costs 141 ms per query; the same exact search on a Qdrant server costs
41.0 ms p50 from a laptop *including the network round trip*, and HNSW trims that to 36.4 ms while
returning 92.5 % of the exact top-10, which costs 0.7 R@1 ([`evaluation.md`](evaluation.md)).
Honestly: at 29k points the network dominates — the server beats local brute force 3.5×, but HNSW
beats exact search by 5 ms. The approximate index is insurance for the scale the design claims, and
C4 owes the presentation a curve on millions of synthetic vectors to show where it starts to
matter.

## Scope: what we deliberately don't do

- **No audio, speech or music.** Why: it is a second pipeline (ASR, a text index, fusing two score
  distributions) for a different kind of query. It is also our biggest known gap — "a band performs
  a song" is a documented failure in [`evaluation.md`](evaluation.md), and CLIP cannot fix it,
  because it never hears anything.
- **No on-screen text / OCR.** Why: same cost, and MSR-VTT captions almost never describe text on
  screen, so it would not move any number we can measure.
- **No faces, no identifying people, no object detection.** Why: a different problem with its own
  models, and recognising *who* is in a video carries privacy obligations a course project has no
  business taking on. We search what something looks like, never who it is.
- **No fine-tuning on the benchmark.** Why: it would buy R@1 on MSR-VTT and nothing on a user's
  own footage. Zero-shot is the product requirement, not a shortcut; the trade-off is argued with
  numbers in [`existing-solutions.md`](existing-solutions.md).
- **No generated answers.** No summaries, no captions, no "chat with your video". Why: we return
  evidence — a moment, a score, a thumbnail — and let the person judge. A model that describes the
  footage back to you can be fluently wrong, and we could not evaluate that with Recall@K.
- **No real-time or streaming ingestion.** Why: batch over an archive is the problem we chose;
  live camera feeds are a different architecture (and a different product — NVIDIA VSS does it
  with two datacentre GPUs).
- **No accounts, permissions or multi-tenancy.** Why: one demo deployment, one index, everything
  public to whoever opens the page. Adding auth would be ordinary work and would prove nothing.
- **No video hosting at scale, and no redistributing the dataset.** Why: MSR-VTT is a research
  dataset that is not ours to re-upload; everyone runs `scripts/download_dataset.py`. The public
  demo serves derived data only ([`deployment.md`](deployment.md)).

Everything on this list is a *decision*, not an omission we are hoping nobody notices. Each one has
a place in the architecture where it would attach — audio and OCR as extra vectors or a text index
beside the current one, a video-native encoder behind the same `open_clip` seam, another backend
behind `VectorStore`. None of them would require rewriting what exists.
