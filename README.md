# Semantic Video Retrieval — AI2SEE (Stages 1–4)

Find a moment in a video collection from a natural-language query.
**Stage A** embeds 1 fps overlapping square tiles (`4x2+full`, 9 views/frame,
`float16`) with CLIP `openai/clip-vit-base-patch32`. **Stage B** verifies
candidates with subject-first `yolov8s-worldv2` open-vocabulary detection,
generic CLIP crop-contrast scoring, upper-body HSV/CIELAB color checks,
spatial co-occurrence, lightweight ROI motion cues, and spike-based temporal
event-order scoring.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Model weights (`openai/clip-vit-base-patch32`, ~600 MB from Hugging Face, and
`yolov8s-worldv2.pt`, ~24.7 MB from Ultralytics) download on first run and are
cached locally (gitignored).

## Repository layout

```text
main.py                    # CLI entry point (index / search / contact-sheet)
retrieval/                 # Stage 4 subject-first two-stage grounding helpers
  query_parser.py          #   Subject-first temporal, attribute, co-occurrence & motion parser
  color_verify.py          #   HSV/CIELAB crop & upper-body clothing color verification
  verifier.py              #   YOLO-World v2 + generic CLIP crop contrast + component caches
  grounding_sheet.py       #   Grounded contact sheet (primary/anchor boxes + zoom insets)
benchmark.py               # Cold (unseen) vs warm (3-pass component-cached) benchmark runner
benchmark.json             # Latest recorded CPU/RAM & latency measurements
queries.json               # Public evaluation queries (Q01-Q24)
answers.json               # Final schema-compliant answers (locked at 18/24 strict EXACT)
answers_debug.json         # Per-query audit trail (boxes, rerank terms, color, reason)
contact_sheet.jpg          # Final Stage 4 grounded contact sheet (Q01-Q24)
docs/REPORT_STAGE4.md      # Stage 4 report, strict 5-axis audit, benchmarks & failure analyses
docs/QUESTIONS_BY_STAGE.md # Public queries Q01-Q24 segregated by stage
tests/test_retrieval.py    # Unit & snapshot regression tests (15 tests)
artifacts/baselines/       # Frozen baseline answer JSONs from earlier stages
artifacts/visual/          # Historical stage contact sheets & comparisons
AGENT_LOG.md               # Instruction / check / decision log
CHANGELOG.md               # Stage-by-stage change history
```

> **Stage 4 Summary (`benchmark.json`, `Q01`–`Q24`):** `240` frames / `2160` views (`9v`, `float16`, `2236.9 KiB`, `149.35 s` CPU build), **`1145.9 MB`** peak RAM, cold unseen **`4483.5 ms/q`** median (`9427.0 ms` p95, `120545.4 ms` list), warm 3-pass component-cached **`13.9 ms/q`** median (`199.2 ms` p95, `1773.1 ms` avg list). Strict 5-axis visual audit: **`18 / 24 EXACT`** (`0 FALSE_POS`, `0 FALSE_NEG`, `4/4` absent rejected, `20/20` present found). See [docs/REPORT_STAGE4.md](docs/REPORT_STAGE4.md).

![Final grounded contact sheet](contact_sheet.jpg)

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
(`artifacts/baselines/answers_baseline.json`, `artifacts/visual/contact_sheet_baseline.jpg`): 240 frames,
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

### Before / after (same ranked evidence, `artifacts/visual/comparison_stage2.jpg`)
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

Tests: `python -m pytest` (or `python tests/test_retrieval.py`) — query cleaning (Stage 1 Q05
failure), tile coverage, and tile-rescue aggregation (Stage 2 Q08
failure mode). 3 tests passed.

## Stage 3 — Negative queries and rejection (Q14–Q20, total 20)

Baseline (Stage 2 system, no rejection) saved first:
`artifacts/baselines/answers_baseline_stage3.json` + `contact_sheet_baseline_stage3.jpg`.
It returned FOUND for all 20. Visual inspection of the new frames:
genuine Q15 (freestanding sign — but baseline frame V4@27s is the
wrong video; the sign is in V1 waiting room), Q17 (tan handbag on
black bench, V1@39s), Q19 (sunglasses customer reaching across
snack table, V4@51s); absent Q14 (no cyclist in gym, score 0.305 —
higher than most genuine), Q16 (bus is white, not yellow), Q18
(no yellow helmet), Q20 (no red bicycle in waiting room).
A raw score threshold cannot separate these: genuine scores span
0.222–0.324, absent span 0.232–0.305. Score-distribution features
(z-score, margin over 95th percentile) and CLIP counterfactual
margins alone also overlapped. SigLIP-base sigmoid probabilities
were tested on the candidate frames and were near zero for most
genuine detailed queries, so it was not adopted.

### Rejection rule
For the chosen frame compute:
- `color_diff` = query score − best score of the adjective-stripped
  query. If stripping colours/adjectives improves retrieval, the
  stated attributes are probably absent (yellow bus → "bus" matches
  the white bus better).
- `cf_margin` = query score at the chosen frame − best
  colour/object-swap counterfactual score at the same frame
  (weak gate; CLIP margins are ~0 even when genuine).

Reject (`{"id": ..., "status": "NOT_FOUND"}`) when
`color_diff < -0.004 and cf_margin < 0.002`.

Calibration: thresholds were grid-searched (balanced accuracy) on
a calibration subset only — Q01–Q13 as genuine plus 25 synthetic
absent queries made by swapping a colour/object in Q01–Q13
(e.g. "red bus", "riding a boat"). Calibration result: 11/13
genuine kept (Q04, Q07 lost), 9/25 synthetic absent rejected.
Q14–Q20 were then evaluated untouched by the tuning.

### Results on all 20 (`answers.json`, `artifacts/visual/contact_sheet_stage3.jpg`)
Contact sheet marks FOUND with a green border/label and NOT_FOUND
with a red border/label, showing the rejected candidate frame.

| Group | Baseline | With rejection |
|-------|----------|----------------|
| Genuine Q01–Q13, Q15, Q17, Q19 (16) | 16 FOUND (Q15 wrong frame) | 13 FOUND, 3 lost (Q04, Q07, Q17) |
| Absent Q14, Q16, Q18, Q20 (4) | 4 false FOUND | **4 NOT_FOUND** |
| Held-out Q14–Q20 | 3 genuine + 4 false | Q15/Q19 kept, Q17 lost, 4/4 absent rejected |

Cost: counterfactual text embeddings raise warm query latency to
`5455.6 ms` for 20 queries (`272.8 ms/query`) unbatched on CPU; batching
and deduplicating all probe strings + vectorising `aggregate_scores_batch`
and scoring counterfactuals only on the 7 views of the chosen frame cut
this to `4013.1 ms` (`200.7 ms/query`) with identical `answers.json`.
Per-query rejection features (`score`, `score_pct`, `score_z`,
`color_diff`, `cf_margin`, `decision`) are audited in `answers_debug.json`.
We also evaluated a balanced 5-fold CV logistic regression over
`[color_diff, cf_margin, raw_score, score_z]` on `Q01–Q13` + 66
systematic colour/object/location swaps (`Precision=0.190, Recall=0.615,
F1=0.291`); letting `raw_score` enter linearly allowed scene-heavy
near-misses like `Q14` (`0.3047`) to pass, so the non-compensatory
`color_diff` + `cf_margin` gate was kept.

Known limits: Q15 is kept but its frame is wrong
(retrieval miss, not a rejection failure); small-object genuine
queries whose colour words hurt CLIP (Q04 pink bench, Q07 red
hydrant, Q17 handbag) are the false rejections.

## Stage 4 — Repeated search, temporal ordering & latency (Q01–Q24)
- **Temporal event-order scoring (`parse_temporal` + `apply_temporal`):**
  Handles both leading (`After <cond>, show <event>`) and trailing
  (`<event> before/after <cond>`) clauses, scoring a `20 s` neighbouring
  1 fps window (`[t-20, t-1]` for `after`, `[t+1, t+20]` for `before`).
  Fixed `Q23` from wrong video `V1@39.0s` to `V4@8.0s` (snack table).
- **Speedup (`counterfactuals(..., limit=4)`):** Capping counterfactual
  probes to 4 diverse swaps per query cut warm median latency from
  `160.7 ms/query` (`p95=374.3 ms`) to `51.4 ms/query` (`p95=63.5 ms`)
  across 3 warm passes (72 query runs) on CPU (`3.13×` median speedup).
- See `docs/REPORT_STAGE4.md` for full cold/warm benchmarks, two failure
  analyses (`Q23`, `Q22`), and `artifacts/visual/contact_sheet_stage4.jpg`.
- Tests: `python -m pytest` (or `python tests/test_retrieval.py`) — 7 tests passed.

### Stage 4 Subject-First Grounded Upgrade (`retrieval/`, `contact_sheet.jpg`)
- **Stage A:** `openai/clip-vit-base-patch32` with `4x2+full` overlapping
  square tiles (9 views/frame, `scale=0.55`), blank-wall texture weighting,
  `float16` embeddings (`2236.9 KiB`, `149.35 s` CPU for 4 videos), per-video
  diverse candidate pool (global Top-4 + top-1 per missing video, `<= 8`),
  `SCENE_GATE_MARGIN=0.035`, and spike-based temporal anchor gating
  (`v_spike = v_peak - v_median`).
- **Stage B:** `yolov8s-worldv2` (`imgsz=1280`) prompted strictly with
  subject-first parsed target noun phrases (zero container fallbacks),
  two-level support-ROI fallback for small tabletop items, fixed
  query-independent generic CLIP crop contrast verification, upper-body
  HSV/CIELAB clothing color checks, overlap-based `on`/`wearing`/`left_of`
  (soft `in_front_of`/`behind`) co-occurrence verification, and lightweight
  `[t-1s, t, t+1s]` ROI motion centroid deltas.
- **Component-level caching (no query→answer cache):** in-memory YOLO-World
  vocabulary text-feature cache (`_vocab_feat_cache`) and in-memory + disk
  normalized `float32` CLIP crop-embedding cache (`index/crop_cache.npz`,
  `921.5 KiB`, gitignored; kept `float32` for bit-exact `answers.json`
  SHA-256 parity `A4D74B70D50318484E0F889E93B942BB73EAACE7B7F329A7B79014D4B1ED5ECB`).
- **Benchmarks (`benchmark.py` → `benchmark.json`, CPU / `7.34 GB` RAM):**
  Peak RAM **`1145.9 MB`**; cold unseen (empty caches) median **`4483.5 ms/q`**
  (`p95=9427.0 ms`, list `120545.4 ms`); warm repeated (3 passes, 72 runs)
  median **`13.9 ms/q`** (`p95=199.2 ms`, avg list `1773.1 ms`, `102×` speedup
  from `1423.8 ms/q` uncached).
- **Strict 5-axis visual audit (`Q01`–`Q24`):** **`18 / 24 EXACT`**
  (`2 RIGHT_CLIP_WRONG_BOX`: `Q09, Q19`; `2 WRONG_TIME`: `Q13, Q22`;
  `2 WRONG_CLIP`: `Q11, Q23`; **`0 FALSE_POS`**, **`0 FALSE_NEG`**, `4/4` absent
  rejected). Note: `V1.mp4`/`V2.mp4` filenames are flipped relative to
  `CREDIT.txt` (`V1` = indoor waiting area, `V2` = parking lot). Full details
  and failure analyses in [docs/REPORT_STAGE4.md](docs/REPORT_STAGE4.md).
- **Visual output:** `contact_sheet.jpg` (also saved at
  `artifacts/visual/contact_sheet_stage4_grounded.jpg`) — yellow primary boxes,
  cyan secondary anchor boxes, zoom insets for small objects (`<8%` frame area),
  and explicit reason lines for `FOUND` / `NOT_FOUND`.
- **Tests:** `python -m pytest -v` (or `python tests/test_retrieval.py`) — **15 tests passed**.

Contact-sheet squares: with `--index index`, each frame also gets a
square drawn around the best-matching tile region for that query
(yellow for FOUND, orange for the rejected NOT_FOUND candidate),
labelled `best tile tile<row><col> <tile score>`. This is the tile
whose embedding scored highest at the chosen frame -- a localisation
hint from the tiling pipeline, not an object-detector bounding box,
so the square shows *where the match came from*, at tile granularity
(side = 75% of frame height).
