# Demo script (D4)

A 4-minute live demo of the search, with the exact queries to type, what each one proves, and
what to say when it goes wrong. For the defense the demo runs on the **full MSR-VTT index —
10,000 clips, 41 h, ~29,234 segments** (`ViT-B-32 / laion2b_s34b_b79k`).

> **Re-run every query once the full index is built.** The scores below were verified on
> 2026-12-01 against a 1,822-clip subset; they are a sanity baseline, not the numbers you will
> see on stage. Hits get *better* with ten thousand clips, and one of them stops being a failure
> — see [The failure, and why it must be re-picked](#the-failure-and-why-it-must-be-re-picked).
>
> ```
> for q in "a man cooking in a kitchen" "someone putting on makeup"; do
>   curl -s localhost:8000/search -H 'content-type: application/json' \
>     -d "{\"query\": \"$q\", \"k\": 3}" | python -m json.tool | grep -E 'score|video_title'
> done
> ```

## Before you start

- [ ] API running: `SVS_QDRANT_PATH=data/qdrant python -m uvicorn svs.api:app --port 8000`
- [ ] `curl -s localhost:8000/health` reports the full index — about **29,234 points**. Far fewer
      means you are demoing a subset: say the real number on stage or re-index
- [ ] Browser at `http://localhost:8000`, **one tab**, zoom 100–125 %, no other tabs visible
- [ ] Sound off, notifications off, the laptop on power
- [ ] One short `.mp4` on the desktop for the upload step, named something readable
      (`kitchen-demo.mp4`) — the `video_id` comes from the file name, so a new name means a new
      video even if the content is already indexed
- [ ] The screen recording (see [Fallback](#fallback)) open in another window, ready to play

## The queries

Five on stage, two spare. Four of the five are example chips under the search bar, so they are
one click — only "someone putting on makeup" has to be typed.

| # | Query | Proves | On the 1,822-clip subset (re-verify) |
|---|---|---|---|
| 1 | a man cooking in a kitchen | moments, not files | 0.318 · video2551 · 15–20 s |
| 2 | someone putting on makeup | **the "wow"** — three different videos, all right | 0.321 · video1444 · 5–11 s |
| 3 | a cartoon character dancing | style, not just objects | 0.287 · video1165 |
| 4 | people dancing at a party | a second domain, no tuning between them | 0.293 · video7030 |
| 5 | a band performs a song | **the honest failure** — it cannot hear | 0.278 · video1296 |
| — | a plate of food on a table | spare, clean and quick | 0.280 · video1364 |
| — | a basketball game | spare; finds a real game *and* a logo | 0.321 · video1652 |

## The script (≈4 minutes)

**0:00 — what this is (20 s).**
"This is our search over ten thousand video clips — 41 hours. Nobody labelled them. No titles,
no tags, no transcripts. The system watched every clip and nothing else."

**0:20 — query 1, the shape of an answer (45 s).**
Click the chip **a man cooking in a kitchen**.
"Twelve moments in about 40 milliseconds. Look at what a result is: not a file — a video, a time
range, a score." Click the first hit; the player opens under the row and starts at 15 seconds.
"That is the whole point. It takes you to the second, not to the file."
*The top three are all the same kitchen video at different moments — say so, it shows segments
are ranked independently.*

**1:05 — query 2, the wow (45 s).**
Type **someone putting on makeup**.
"Three different videos, three different people, all correct, scores 0.32 to 0.31. No file name
contains the word makeup. Nobody wrote a description. The model is reading the pixels."
*This is the moment to pause for two seconds and let them look at the thumbnails.*

**1:50 — query 3, it is not a tag list (30 s).**
Click **a cartoon character dancing**.
"'Cartoon' is not an object — it is a style, and it still works, because the text and the frames
live in the same vector space."

**2:20 — upload (40 s).**
Open **Add a video**, drop in `kitchen-demo.mp4`.
"It gets cut into five-second segments, each segment gets four frames, each frame goes through
CLIP, the vectors go to Qdrant." Watch `queued → processing → indexing → done`.
Go back to **Search** and find the clip you just uploaded.
"It is searchable in the same session, and nothing else had to be re-indexed."

**3:00 — the honest failure (45 s).**
Type **a band performs a song**.
"These look right — and that is exactly the problem. We cannot tell you whether a single one of
them has music in it. The system never heard a sound: it matched pictures of people holding
instruments. A query about what you *hear* cannot be answered by a model that only sees frames.
That is our single biggest gap, it is written down in our evaluation doc, and the fix is a second
index of Whisper transcripts — not a better image model."

**3:45 — close (20 s).**
"Zero-shot. No training on this dataset, no labels, no transcripts. 36 milliseconds a query on
the cloud index, and the whole pipeline runs on a laptop."

## The failure, and why it must be re-picked

A demo needs one honest failure, and there are two kinds. **Only one of them survives a bigger
index.**

- **Structural.** The system has no audio, so any query about sound — "a band performs a
  song", "someone saying thank you", "the part where they explain the price" — cannot be
  answered, no matter how many clips you index. This is the one on stage, because ten thousand
  clips cannot fix it.
- **Accidental.** "a dog running on the beach" failed on the 1,822-clip subset simply
  because no such clip was in it. With all ten thousand MSR-VTT clips there probably *is* one —
  and it is an example chip in the UI, so somebody may well click it. **Run it before the
  defense.** If it now works, use it as a fifth success and say so; if it still returns running
  animals and empty beaches, you have a second, sharper failure about loose concept binding.

Either way, do not promise a failure you have not re-tested on the index you will actually be
demoing.

## Fallback

A live demo at a defense fails on battery, network or a stale index, so record it first:

1. Run through the script once with the API up.
2. Record with **⌘⇧5** (macOS) or **Win+G** (Windows) — screen only, no webcam, no microphone;
   narrate live instead, so the recording stays usable even if the timing differs.
3. Keep it **under 4 minutes**, export as `.mp4`, and put it in the Google Drive folder next to
   the presentation (D5).
4. Open it in a window *behind* the browser before you start presenting. If anything breaks,
   switch windows and keep talking — do not debug on stage.

If the UI is up but every search 503s, the index is unreachable: say "the vector database is not
answering, here is the recording", and move on. If the page does not load at all, the API is
down — same move. Restart commands belong in the README, not in the defense.

## Known rough edges, in case someone asks

- **Thumbnails can be dark.** The thumbnail is the frame at the segment midpoint; a cut or a dark
  frame there looks like nothing. The hit is still correct — play it.
- **Scores are cosine similarity, roughly 0.2–0.35 for a good hit.** They are not probabilities
  and not comparable across models; they rank, they do not certify.
- **Only `data/frames`, `data/raw` and `data/sample` are served**, so a clip ingested from
  anywhere else has no play button, by design.
- **The local index opens in one process only.** If you re-index during the demo, the API must be
  stopped first — so do not re-index during the demo.
