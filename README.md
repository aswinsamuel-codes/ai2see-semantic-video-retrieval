# Semantic Video Retrieval — AI2SEE Stage 1

Find a moment in a video collection from a natural-language query.
Frames are embedded once with CLIP; queries are embedded with the CLIP
text encoder and matched by cosine similarity.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Model weights (`openai/clip-vit-base-patch32`, ~600 MB) download from
Hugging Face on first run and are cached locally.

## Usage

Put videos in a folder, named by video ID (e.g. `videos/V1.mp4`).
Original footage is never committed to this repo.

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python main.py contact-sheet --videos videos --queries queries.json \
    --answers answers.json --out contact_sheet.jpg
```

`search` runs in a separate process and loads the saved index
(`index/embeddings.npz` + `index/index.json`); it does not re-index.

Output: one JSON object per query —
`{"id", "status": "FOUND", "video_id", "time_s", "score"}` where
`time_s` is seconds from the start of that clip and `score` is the
cosine similarity between the CLIP text and image embeddings
(typically 0.15–0.35 for a good match; it is a ranking score, not a
calibrated probability).

## Design choices

- **Model:** CLIP `openai/clip-vit-base-patch32` via Hugging Face
  `transformers`. Image and text live in one 512-d space, so retrieval
  is a single matrix multiply. Zero-shot: no training data needed.
- **Sampling: 1 fps.** The clips are fixed-camera surveillance-style
  video; events (bus passing, person walking) last several seconds, so
  1 fps keeps a frame inside every event while keeping the index tiny
  (60 frames/minute/video). Trade-off: a sub-second event could fall
  between samples — acceptable for a baseline, revisited in Stage 2.
  Timestamps are preserved relative to the supplied MP4.
- **Index:** L2-normalised float32 embeddings in a compressed `.npz`,
  plus JSON metadata (model id, device, sample rate, per-frame
  video_id/time). 120 frames → 230 KiB.
- **Query cleaning:** strip a leading "Find/Show" and any trailing
  temporal clause ("...after the bus and bicycle are gone"). See
  failure analysis below — this was an evidence-driven fix, not a guess.

## Stage 1 results (verified visually on the contact sheet)

| Query | Answer | Score | Evidence visible? |
|-------|--------|-------|-------------------|
| Q01 indoor waiting area, rows of benches | V1 @ 47.0s | 0.300 | Yes |
| Q02 large white bus in parking-lot foreground | V2 @ 18.0s | 0.327 | Yes |
| Q03 bicycle between parked cars | V2 @ 34.0s | 0.295 | Yes |
| Q04 person on pink/red bench near window | V1 @ 19.0s | 0.197 | Yes (small, background) |
| Q05 pedestrian after bus/bicycle gone | V2 @ 52.0s | 0.234 | Yes |

5/5 after query cleaning; 4/5 before (see below).

## Weak / surprising result — Q05, and the fix

With the raw query *"Show a pedestrian walking left across the
foreground after the bus and bicycle are gone"*, the top hit was
**V2 @ 19s, score 0.222 — a frame dominated by the bus itself**, the
exact thing the query says should be gone.

Explanation (testable): CLIP scores a single frame against the whole
sentence and behaves largely like a bag of concepts. It has no
representation of negation ("gone") or temporal order ("after"), so
the strong nouns *bus* and *bicycle* pull retrieval toward frames
containing them. Prediction: removing the temporal clause should move
the top hit to an actual pedestrian frame. Test: searching only
*"a pedestrian walking left across the foreground"* returned
**V2 @ 52s** (pedestrian mid-frame, bus/bicycle absent from the
foreground), and simpler variants ("a person walking in a parking
lot", 0.301) agreed on the same 49–57s window. The fix was then
applied generically in `clean_query()` and all five queries were
re-verified on the contact sheet — no per-query hand-tuning.

Known limitation: stripping temporal clauses cannot express genuine
before/after ordering; that needs sequence-level reasoning (Stage 4).
Q04's low score (0.197) also flags a real weakness: the pink bench and
seated person are small background objects, and CLIP's global frame
embedding dilutes them — the Stage 2 problem.

## Measured performance (this run)

- Device: CPU; CUDA used automatically if present
- Frames processed: 120 (2 videos × 60s @ 1 fps)
- Indexing time: 39.51 s (model load excluded; dominated by CPU CLIP inference)
- Index size: 230.8 KiB (`embeddings.npz` + `index.json`)
- Warm query latency: 56.4 ms for 5 queries (11.3 ms/query), model already loaded

## Data credit

MEVA / Multiview Extended Video with Activities — Kitware Inc. and
IARPA, CC BY 4.0 (https://mevadata.org/). Excerpts trimmed/muted/
renamed by AI2SEE for this exercise. Footage is not included in this
repository; `contact_sheet.jpg` shows single retrieved frames only.
