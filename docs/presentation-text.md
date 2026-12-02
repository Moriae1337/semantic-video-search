# What to say (D5)

The spoken script for [`presentation.html`](presentation.html), slide by slide. The demo wording
is not repeated here — it lives in [`demo-script.md`](demo-script.md) and takes slide 19.

**Length.** The per-slide budgets below add up to **~16:15 of talking plus the 4-minute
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

## 7 · Why this is big data — *A, 1:00*

"Why is this a big data problem? Four numbers.

**Volume.** 6.5 gigabytes of video go in, and we read them once. 60 megabytes of vectors come
out, and every search runs over those. So the heavy work happens offline, and the service that
runs all the time keeps only the small part.

**Unstructured data.** Video has no fields or rows. You don't even know the duration until you
decode the file. So we make the segments, frames and vectors ourselves.

**Parallelism.** Spark decoded 8.1 hours of video in 37 seconds on 16 cores, 789 times faster
than realtime. Decoding runs on the CPU and the GPU computes the vectors, so they are two separate
stages. If something crashes, we lose one video, not the whole run.

**Vector index.** 36 milliseconds a query on Qdrant Cloud, network included. How it works and
what it gives up is on slide 15.

Now, how the pipeline works."

## 8 · How the Spark pipeline works — *A, 1:00*

"This is how the pipeline runs on Apache Spark.

Top row, left to right. Spark gets a list of ten thousand file paths, not the files themselves.
Decoding runs on 16 processor cores, eight tasks per core, so one slow video doesn't hold up a
whole core. The result goes into a data lake: Parquet files with each video's segments and frames.

Then CLIP turns the frames into vectors on the GPU. There is one GPU, so this is a separate stage.
The vectors go back into the lake, and every partition writes its part into Qdrant at the same
time.

Second row: new files. Drop an mp4 into the inbox folder, and Structured Streaming runs it through
the same stages. It remembers what is already done, so after a restart nothing is indexed twice.

Bottom row: since everything is in Parquet, Spark SQL can answer questions about the archive, by
category, duration or resolution. The exact kNN on the right comes later, on slide 16."

## 9 · Scaling with cores — *A, 1:00*

"What do more cores buy? We measured it on two thousand videos, eight hours of footage.

The green line is the one that matters. On one core, processing runs 147 times faster than
realtime; on sixteen, 789 times. So 16 cores made it 5.4 times faster, not 16. There are three
reasons.

One: where the data lives. The orange line is the same videos on the Windows disk. WSL reads them
more slowly, and on one core it takes almost twice as long. The data should sit next to whatever
processes it.

Two: FFmpeg has its own threads. The purple line is with them on. One core looks fast, but on
sixteen the tasks get in each other's way. With one thread per task, Spark spreads the work across
the cores. That's the green line.

Three: about 13 percent of the work doesn't run in parallel: start-up, handing out tasks, writing
files. By Amdahl's law that caps the speedup on this machine at 7.7 times, however many cores you
add.

And Spark itself adds almost nothing here: it matches a plain Python process pool on the same
work. B, the model."

## 10 · Text and frames in one space — *B, 0:45*

"The key idea of the model: text and frames end up in one vector space.

CLIP turns both a frame and a sentence into a vector of 512 numbers. The closer the meaning, the
closer the vectors.

We cut each video into five-second segments and take four frames from each. CLIP computes a vector
for every frame, and the segment vector is the mean of the four. The query becomes a vector too,
and the result is the segments with the nearest vectors.

Why the mean, and why no fine-tuning, we covered on slide 5. C, the system."

## 11 · How search works — *C, 1:00*

"This is how search works.

The top row is indexing, and it happens once. It's the Spark pipeline from slide 8: videos become
vectors, and the vectors go into Qdrant. With each vector we store its video, start, end and
thumbnail.

The bottom row happens on every query. A query comes from the web page, through REST, or through
MCP from an AI agent. The API on Render loads the model once at start-up. The CLIP text part turns
the sentence into a vector, Qdrant finds the nearest segments, and you get them back with
timestamps.

Search needs no GPU. We exported the CLIP text part to ONNX, and it runs on a free server without
one. The GPU is needed only for indexing, and only once."

## 12 · Four ways to use the search — *C, 0:45*

"There are four ways to use the search.

The web page: you type a query and see thumbnails with timestamps. Click one, and the video plays
from the right second and stops at the end of the segment.

Your own video: the file is accepted at once, and cutting and vectors are computed in the
background. Once it is processed, you can search it. This works in the local version; the free
server has no video decoder.

A REST API, so other programs can use the same search, with documentation and a simple Gradio
page for a quick check. And MCP, so an AI agent can call search as a tool: it writes the query in
English itself and looks at the thumbnails. The screenshot is a real chat with Claude through our
MCP server.

One detail: we don't cut clips. The player opens the source video at the right moment, so there is
no separate clip storage and no processing per view.

B, the numbers."

## 13 · Quality — *B, 1:00*

"Now quality.

How we measure: a human caption of a video is the query, and the correct answer is that video. We
compare only with work measured the same way.

Among the 2,990 test videos, our system ranks the right one first 23.5 percent of the time.
Portillo-Quintero, who described this same approach, had 21.4. So we are on par with the
published result, with no fine-tuning at all.

The third row is search over all ten thousand videos, as in the demo. There it's 16.0, because
the right video has to compete with seven thousand more."

## 14 · A bigger model is more accurate — *B, 0:45*

"Is ViT-B-32 the right model? We tested three more on exactly the same frames: Spark only
recomputed the vectors from frames it already had, so no video was decoded again.

ViT-L-14 is the best: 27.7 R@1 against our 23.5, and 58 percent in the top ten. But it took 27
minutes of GPU to index the archive, eight times longer than ViT-B-32, and its vectors are half
again as large. ViT-B-16 and SigLIP sit in between.

So for the demo we keep ViT-B-32. For a big archive on a GPU server, ViT-L-14 is worth it, and
switching is a config change."

## 15 · Where the time goes — *C, 0:45*

"Where the time goes.

Indexing all ten thousand videos took 11 minutes on one machine: 3 minutes of cutting on 16
cores, 5 minutes for the vectors on the GPU, and 2.6 minutes to write into Qdrant.

Search is 36 milliseconds a query to Qdrant Cloud from a laptop. Most of that is the network; the
search itself takes 2 to 3 milliseconds on the server.

And the cost of approximate search. HNSW finds 92.5 percent of what exact search would, and R@1
drops by only 0.7, from 16.0 to 15.3. What happens as the index grows is on slide 17."

## 16 · Exact search as MapReduce — *C, 0:45*

"One more Spark job, and it checks the index.

HNSW is approximate, so how do you know what it misses? You need the exact answer. Spark computes
it as MapReduce. Map: each partition compares its vectors with all queries and keeps the ten
nearest for each. Reduce: Spark merges these lists into the overall ten nearest. Only the short
lists travel between nodes.

On our 29 thousand real vectors that's 7 milliseconds per query in a batch of 500. Then we grew
the set 31 times with copies, to 906 thousand, and it took 419 milliseconds per query in a batch
of 100. On the real vectors Spark found the same ten nearest as Qdrant's exact search for all 500
queries, so the MapReduce is correct.

It is not a replacement for HNSW: Spark answers a batch of queries, HNSW answers one person in
milliseconds. We need both."

## 17 · Search at scale — *C, 0:45*

"Last question about scale: what happens to search when the index grows? We loaded the index
into a local Qdrant server at four sizes, from 29 thousand to 906 thousand vectors, with Spark
writing from 16 partitions at once.

Exact search grows with the index: 2.5 milliseconds at 29 thousand, 80 at 906 thousand. At
millions it is too slow for live search. HNSW stays at 2 to 3 milliseconds at every size.

What we lose. On our real vectors HNSW finds 99 percent of the ten nearest. At 906 thousand it is
85, because every clip there has 30 almost identical copies, a deliberately hard case. And
compressing to int8 gives the same accuracy with four times less memory."

## 18 · Where the system gets it wrong — *B, 0:45*

"Where the system gets it wrong.

It can't hear. 'A band performs a song' finds frames with bands, and they look right, but we
can't tell whether music is actually playing: the model only sees frames. That's our main gap,
so audio is first on the plan, and you'll see it live in a minute.

It always returns something. If the archive has nothing that matches, search still shows the
nearest thing. That's why we show a similarity score next to every result, and the person decides.

And similar videos hurt the score. For 'a group is dancing' the correct clip is only 2,851st,
because MSR-VTT has hundreds of dance clips. What it finds fits, but R@1 counts it as a miss."

## 19 · Demo — *D, 4:00*

Follow [`demo-script.md`](demo-script.md). Opening line:

"Everything you've heard is running right now on ten thousand videos, 41 hours. Search doesn't
use the dataset's captions, only the frames. Four queries that work, one that doesn't, and I'll
tell you why."

## 20 · What the project shows — *D, 0:45*

"Four conclusions.

Search without fine-tuning is already useful. Among 2,990 videos the right one is ranked first
for 23.5 percent of queries, on par with the published result.

Search for moments, not files. Five-second segments give the exact place even in a two-hour
recording.

Open components are safer than ready-made products. While we were writing the review, Marqo shut
down its open-source project. CLIP, Qdrant and Spark are still here, and each can be replaced on
its own.

And the big data part is real. Spark processed 41 hours of video in 11 minutes on one machine,
16 cores made it 5.4 times faster, and we explained why not more. Exact search as MapReduce checks
the index.

What we would do next: audio through Whisper, to search speech too; the same pipeline on a
cluster and ViT-L-14 on a GPU server; a model that understands motion; and cutting by scene
instead of every five seconds."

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
