# Changelog

## Stage 1 — Semantic video retrieval baseline
- `main.py index`: 1 fps sampling, CLIP `openai/clip-vit-base-patch32`
  frame embeddings saved to `embeddings.npz` + `index.json`.
- `main.py search`: separate process, loads saved index, cosine
  similarity over all frames, one answer per query.
- `main.py contact-sheet`: best frame per query with id/timestamp/score.
- Query cleaning (strip "Find/Show" + trailing temporal clause) after
  Q05 verification failure showed CLIP matching the bus in
  "...after the bus ... are gone" (V1@19s → corrected V1@52s).
- Results: 5/5 queries visually verified on contact sheet.

## Stage 2 — Small objects and interactions
- Added V3 (gym) + V4 (hallway/lockers); queries extended to Q01–Q13.
- Froze baseline first: `artifacts/baselines/answers_baseline.json` +
  `artifacts/visual/contact_sheet_baseline.jpg` (Q08 miss: V2 waiting area instead of
  V3 gym drink dispensers).
- Crop tiling: full frame + 6 overlapping square tiles per frame,
  score = 0.5*full + 0.5*best tile. Q08 fixed to V3@15s; Q01–Q05
  no regression. `artifacts/visual/comparison_stage2.jpg` shows before/after frames.
- Rejected variants (tested): aspect-distorting 2x2 tiles regressed
  Q01/Q05; pure tile-max inflated scores.
- Added `tests/test_retrieval.py` (3 tests). Index 3.26 MB, indexing
  308.3s CPU, warm query 93 ms/query.

## Stage 3 — Negative queries and research
- Queries extended to Q01–Q20 (V1–V4). Baseline saved:
  `artifacts/baselines/answers_baseline_stage3.json`, `contact_sheet_baseline_stage3.jpg`
  (all FOUND; absent Q14/Q16/Q18/Q20 false matches, Q15 wrong frame).
- Rejection in `search`: colour/adjective-strip diff + counterfactual
  swap margin; NOT_FOUND format `{"id","status":"NOT_FOUND"}`.
  Thresholds calibrated on Q01–Q13 + 25 synthetic absent swaps,
  evaluated on held-out Q14–Q20: 4/4 absent rejected, Q17 genuine
  lost there; overall 13/16 genuine kept, 4/4 absent rejected.
- Contact sheet now marks FOUND green / NOT_FOUND red with the
  rejected candidate frame (`--candidates` baseline answers).
- Tests: 4 passed (added rejection rule test).
- Contact sheet: `--index` draws a square around the best-matching
  tile region per query (yellow FOUND / orange NOT_FOUND candidate),
  labelled with tile name + tile score. Tests: 5 passed.
- Phase 0/1/3 hardening: verified `answers.json` byte-for-byte match
  against `main.py search` and added `test_search_matches_committed_answers()`
  (6 tests passed); added `answers_debug.json` audit trail; evaluated
  balanced 5-fold CV logistic regression on 13 genuine + 66 synthetic
  absent swaps (`Precision=0.190, Recall=0.615, F1=0.291`); batched and
  deduplicated probe embeddings + vectorised `aggregate_scores_batch`
  (`5455.6 ms` → `4013.1 ms` for 20 queries, `272.8` → `200.7 ms/query`).

## Stage 4 — Repeated search & temporal ordering (Q01–Q24)
- Extended `queries.json` to `all_public.json` (`Q01`–`Q24`); saved Stage 3
  baseline on `Q01`–`Q24` to `artifacts/baselines/answers_baseline_stage4.json` and
  `artifacts/visual/contact_sheet_baseline_stage4.jpg`.
- Added `parse_temporal()` + `clean_cond()` + `apply_temporal()` in `main.py`
  for leading/trailing `before`/`after` window scoring (`Q23` fixed from
  `V1@39.0s` to `V4@8.0s`).
- Capped `counterfactuals(..., limit=4)` for a `3.13×` warm median speedup
  (`160.7 ms` → `51.4 ms/query`, `p95` `374.3 ms` → `63.5 ms/query`).
- Updated `cmd_contact_sheet()` to read `candidate_video_id`/`candidate_time_s`
  from `answers_debug.json` and generated `artifacts/visual/contact_sheet_stage4.jpg`.
- Added `docs/REPORT_STAGE4.md` and `test_parse_temporal_and_event_order()`
  (`7 tests passed`).

## Stage 4 Grounding Upgrade (uncommitted, awaiting review)
- Added `retrieval/` package (`query_parser.py`, `color_verify.py`,
  `verifier.py`, `grounding_sheet.py`) without altering the `index`/`search`
  CLI or overwriting frozen `artifacts/baselines/answers_baseline*.json` /
  `artifacts/visual/contact_sheet_baseline*.jpg`.
- Upgraded Stage A indexing to `4x2+full` overlapping square tiles (9 views/frame,
  `scale=0.55`), blank-wall texture weighting, and `float16` embeddings
  (`2236.9 KiB`, `-31.6%` vs `3268.0 KiB` at 7v `float32`; `149.35 s` CPU).
- Added Stage B open-vocabulary grounding (`yolov8s-worldv2`, `imgsz=1280`,
  `730.8 MB` peak RAM) with batched Pass 1 + focused single-noun Pass 2 and
  HSV/CIELAB crop color verification (`white` floor `0.06`, 2x2 sub-region mode
  for container alias fallbacks).
- Fixed `cf_margin` bug on temporal queries (`Q05/Q22/Q23/Q24` no longer `0.0`),
  added separated anchor window + anchor-absent penalty (`-0.18`), explicit
  `reason` strings in `answers_debug.json`, and `artifacts/visual/contact_sheet_stage4_grounded.jpg`
  (copied to root `contact_sheet.jpg`; tight boxes, no blank `NOT_FOUND` tiles, zoom insets for `<8%` area boxes).
- Added `benchmark.py` -> `benchmark.json` (cold unseen vs 3-pass warm repeated).
- Tightened `apply_temporal()` `after X is gone` anchor-presence gate
  (`v_peak >= g_max - 0.025` when `g_std >= 0.010`), fixing `Q05` from
  `V3@50.0s` (gym) to `V2@52.0s` (parking lot pedestrian, `person 0.83`).
- Added `docs/QUESTIONS_BY_STAGE.md` listing `Q01`–`Q24` segregated by stage.
- Honest remaining misses logged: `Q11` (`V1@26s` vs `V4`),
  `Q15` (`V4@27s` fire placard vs `V1`), `Q23` (`V1@26s` vs `V4`).
- Updated `tests/test_retrieval.py` (`10 tests`) and `requirements.txt` (`ultralytics`, `psutil`).

## Stage 4 Subject-First Grounding Pass v2 (uncommitted, awaiting visual review)
- Motivated by a strict read-only 5-axis visual audit of `Q01`–`Q24` showing v1
  scored `11 / 24 EXACT`. Zero clip IDs, coordinates, timestamps, query strings,
  or query-specific decoy prompt lists were added.
- `retrieval/query_parser.py`: subject-first parsing (stops promoting props
  like `table`/`chair`/`bench`/`SUV` over the primary subject), support-surface
  extraction, `CooccurConstraint` with spatial relations (`on`, `wearing`,
  `left_of`, `right_of`, soft `in_front_of`/`behind`), clothing torso-color
  isolation (comma/`and` split), pattern extraction (`camouflage`), and
  `motion_cue`.
- `retrieval/color_verify.py`: `upper_body` torso sub-crop (top 15%–55% height,
  center 18%–82% width) and `light blue` / `dark blue` HSV/CIELAB masks.
- `retrieval/verifier.py`: removed container fallbacks (`table` for
  `drink dispenser`/`snack packet`), added fixed query-independent
  `GENERIC_CONTRAST_MAP` CLIP crop verification, two-level support-ROI fallback
  (focused YOLO-World + CLIP 2x2 sub-tiles), cached `conf` filtering, overlap-based
  `on` and `wearing` co-occurrence checks, and candidate selection honoring tight
  spatial constraints.
- `main.py` + `retrieval/grounding_sheet.py`: per-video diverse candidate pool
  (global Top-4 + top-1 per unrepresented video, `MAX_POOL=8`), spike-based
  temporal anchor gating (`v_spike = v_peak - v_median`), lightweight
  `[t-1s, t, t+1s]` ROI motion centroid delta, `SCENE_GATE_MARGIN=0.035`
  preventing low-Stage-A cross-video hijacking, Pass 2 reuse of cached Pass 1
  full-vocabulary detections, and cyan secondary anchor boxes on contact sheets.
- Strict 5-axis visual audit: **`11 / 24 -> 18 / 24 EXACT`** (`Q06, Q08, Q10,
  Q12, Q15, Q21, Q24` flipped; `Q04` retained on seated pink-bench person; `Q14`
  cleanly rejected via scene gate; `0 FALSE_POS`, `0 FALSE_NEG`, `4/4` absent
  rejected). Honest remaining misses: `Q09` (loose ROI), `Q19` (`sunglasses`
  hallucination at `51s`), `Q13` (`V4@40s`), `Q22` (`V2@15s` pre-lift), `Q11`
  (`V1@26s`), `Q23` (`V3@59s`).
- Updated `benchmark.py` / `benchmark.json`: `1145.9 MB` peak RAM, cold unseen
  `4483.5 ms/q` median (`9427.0 ms` p95, `120545.4 ms` list), warm 3-pass
  component-cached `13.9 ms/q` median (`199.2 ms` p95, `1773.1 ms` avg list).
- Added component-level caches (zero ranking changes; `answers.json` SHA-256
  `A4D74B70D50318484E0F889E93B942BB73EAACE7B7F329A7B79014D4B1ED5ECB` verified
  byte-for-byte identical): in-memory YOLO-World vocabulary text-feature cache
  (`_vocab_feat_cache`) and in-memory + disk normalized `float32` CLIP
  crop-embedding cache (`index/crop_cache.npz`, `921.5 KiB`, gitignored;
  kept `float32` after `float16` caused rounding drift on reload).
- Documented `Q13` HSV cool-lighting/low-saturation blue bleed, `Q18`
  `locker-lined` parser modifier note, and `V1`/`V2` filename flip relative to
  `CREDIT.txt`.
- Expanded `tests/test_retrieval.py` to `15 tests`.
