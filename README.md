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
| Q01 indoor waiting area, rows of benches | V2 @ 47.0s | 0.300 | Yes |
| Q02 large white bus in parking-lot foreground | V1 @ 18.0s | 0.327 | Yes |
| Q03 bicycle between parked cars | V1 @ 34.0s | 0.295 | Yes |
| Q04 person on pink/red bench near window | V2 @ 19.0s | 0.197 | Yes (small, background) |
| Q05 pedestrian after bus/bicycle gone | V1 @ 52.0s | 0.234 | Yes |

5/5 after query cleaning; 4/5 before (see below).

## Weak / surprising result — Q05, and the fix

With the raw query *"Show a pedestrian walking left across the
foreground after the bus and bicycle are gone"*, the top hit was
**V1 @ 19s, score 0.222 — a frame dominated by the bus itself**, the
exact thing the query says should be gone.

Explanation (testable): CLIP scores a single frame against the whole
sentence and behaves largely like a bag of concepts. It has no
representation of negation ("gone") or temporal order ("after"), so
the strong nouns *bus* and *bicycle* pull retrieval toward frames
containing them. Prediction: removing the temporal clause should move
the top hit to an actual pedestrian frame. Test: searching only
*"a pedestrian walking left across the foreground"* returned
**V1 @ 52s** (pedestrian mid-frame, bus/bicycle absent from the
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

- Device: CPU (shared cloud VM, ~1.5 cores); CUDA used automatically if present
- Frames processed: 120 (2 videos × 60s @ 1 fps)
- Indexing time: 91.9 s (model load excluded; dominated by CPU CLIP inference)
- Index size: 230 KiB (`embeddings.npz` 224 KiB + `index.json` 7 KiB)
- Warm query latency: ~205 ms for 5 queries (~41 ms/query), model already loaded

## Data credit

MEVA / Multiview Extended Video with Activities — Kitware Inc. and
IARPA, CC BY 4.0 (https://mevadata.org/). Excerpts trimmed/muted/
renamed by AI2SEE for this exercise. Footage is not included in this
repository; `contact_sheet.jpg` shows single retrieved frames only.

## Stage 2 — Small objects and interactions (Q06–Q13, videos V1–V4)

Frozen Stage 1 baseline was run first on all 13 queries
(`answers_baseline.json`, `contact_sheet_baseline.jpg`): 240 frames,
indexing 173.4s CPU, index 461 KiB, warm query 79 ms/query.

Baseline misses inspected: **Q08** (silver drink dispensers near gym
bleachers) returned V2@44s, the waiting area — no dispensers, no gym.
The dispensers sit on a small table at the left edge of V3 and occupy
well under 1% of the 1920px frame; CLIP's 224px whole-frame resize
erases them, so the query matched generic indoor furniture instead.
**Q11** also stayed in V2 in both versions (person bending over a bag
by a bench) — plausible evidence, kept as a known uncertainty rather
than hand-corrected.

Prediction: giving sub-regions their own 224px CLIP input (crop
tiling) should rescue Q08-type queries without changing the model.

### Improvement: overlapping square crop tiling
Each 1 fps frame is indexed as 7 views: the undistorted full frame
plus 6 overlapping square tiles (3 cols x 2 rows, side = 75% of frame
height, ~2.4x effective zoom, no aspect distortion). Frame score =
0.5 * full-frame similarity + 0.5 * best-tile similarity
(`aggregate_scores`). Pure tile-max was rejected in testing: it
inflates scores and regressed large-object queries; an earlier
aspect-distorting 2x2 tiling regressed Q01/Q05 and was replaced by
square tiles. Same CLI interface as Stage 1.

### Before / after (same ranked evidence, `comparison_stage2.jpg`)
| Query | Baseline | Tiled | Verdict |
|-------|----------|-------|---------|
| Q06 camouflage backpack on black bench | V2@19s 0.218 | V2@39s 0.252 | Yes, bag on bench |
| Q07 small red fire hydrant, parking-lot edge | V1@55s 0.274 | V1@55s 0.276 | Same frame; hydrant tiny |
| Q08 silver drink dispensers, gym bleachers | V2@44s 0.222 | **V3@15s 0.239** | **Fixed: gym + drinks table** |
| Q09 orange snack packets near lockers | V4@21s 0.261 | V4@8s 0.270 | Yes, snack table |
| Q10 red top left of chair block | V3@11s 0.314 | V3@7s 0.324 | Yes |
| Q11 black jacket/green shoes/high bun, bending over bag | V2@56s 0.253 | V2@56s 0.269 | Same; uncertain |
| Q12 light blue reaching for drinks | V3@53s 0.260 | V3@53s 0.269 | Yes, at drinks table |
| Q13 blue shirt getting up behind snack table | V4@58s 0.275 | V4@51s 0.284 | Yes |

Regression check Q01–Q05: all five still correct (Q01 V2@47s,
Q02 V1@20s, Q03 V1@34s, Q04 V2@19s, Q05 V1@56s) — no regression.

Cost: indexing 308.3s vs 173.4s baseline on this shared CPU VM
(1680 views vs 240 frames; ~1.8x wall time because tiles are
pre-resized to 224px), index 3.26 MB vs 0.46 MB (~7x), warm query
93 vs 79 ms/query. On a normal laptop both are far faster
(Stage 1 indexed in 31.9s locally).

Tests: `python test_retrieval.py` — query cleaning (Stage 1 Q05
failure), tile coverage, and tile-rescue aggregation (Stage 2 Q08
failure mode). 3 tests passed.

## Stage 3 — Rejection of absent / near-miss queries (Q01–Q20, V1–V4)

Frozen Stage 2 baseline was run on all 20 queries
(`answers_stage3_baseline.json`, `contact_sheet_stage3_baseline.jpg`):
208–261 ms warm latency (~13.0 ms/query locally), returning `FOUND` for
all 20 queries (0/4 absent queries rejected).

### Visual ground-truth inspection of Q14–Q20
- **Genuine (present in V1–V4):**
  - **Q15** (freestanding sign beside pale wall): present in `V1`, though baseline returned `V4@27.0s` (`0.2518`).
  - **Q17** (light-colored handbag on black bench beside seated person in light top): `V1@39.0s` (`0.2321`), verified on zoomed crop.
  - **Q19** (customer in dark sunglasses reaching across snack table): `V4@51.0s` (`0.2521`), verified on zoomed crop.
- **Absent (no matching evidence in V1–V4):**
  - **Q14** (cyclist on wooden gym floor): absent; baseline returned `V3@43.0s` (`0.3047`).
  - **Q16** (bright yellow school bus past parked cars): absent; baseline returned `V2@33.0s` (`0.2810`).
  - **Q18** (person in locker hallway wearing bright yellow motorcycle helmet): absent; baseline returned `V4@31.0s` (`0.2604`).
  - **Q20** (red bicycle beside pink bench in waiting room): absent; baseline returned `V1@20.0s` (`0.2324`).

### Rejection rule (`decide_match`) and calibration split
A query is marked `NOT_FOUND` unless:
- `score >= MIN_SCORE (0.235)`, **and**
- `cross_video_margin >= MIN_MARGIN (0.011)`, where `cross_video_margin = best_score - max_score_in_other_videos`.

Calibration and held-out evaluation were separated:
- **Calibration subset (6 queries: `Q01, Q02, Q05, Q08` genuine; `Q18, Q20` absent):**
  - Kept `4/4` genuine (`Q01, Q02, Q05, Q08`) and rejected `1/2` absent (`Q20` at `0.2324 < 0.235`, `margin=0.0109`). `Q18` (`0.2604`, `margin=0.0358`) was not rejected.
- **Held-out evaluation subset (14 queries: `Q03, Q04, Q06, Q07, Q09, Q10, Q11, Q12, Q13, Q15, Q17, Q19` genuine; `Q14, Q16` absent):**
  - Kept `8/12` genuine (`Q03, Q06, Q07, Q09, Q10, Q11, Q12`, plus `Q15` on wrong video `V4`), lost `4/12` genuine (`Q04` `0.2223`, `Q17` `0.2321`, `Q13` `margin=0.0090`, `Q19` `margin=0.0075`), and did not reject `Q14` (`0.3047`, `margin=0.0408`) or `Q16` (`0.2810`, `margin=0.0823`).

### Baseline vs Stage 3 summary (all 20 queries)
- **False matches rejected:** `1/4` (`Q20` rejected; `Q14, Q16, Q18` remain false positives).
- **Genuine matches lost:** `4/16` (`Q04, Q13, Q17, Q19`); `12/16` retained.
- **Why near-misses survive score+margin:** Single-encoder CLIP cosine similarity is dominated by matching scene context ("wooden floor of the gym", "parked cars", "locker-lined hallway"), which gives high scores and strong cross-video margins even when the foreground detail ("cyclist", "yellow school bus", "yellow helmet") is absent. Rejecting those reliably requires object/attribute-level verification (e.g. detector or VLM reranker) rather than global cosine thresholds alone.

Tests: `python test_retrieval.py` — 4 tests passed (added `decide_match` rejection/acceptance unit test).
