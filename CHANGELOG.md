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
- Froze baseline first: `answers_baseline.json` +
  `contact_sheet_baseline.jpg` (Q08 miss: V2 waiting area instead of
  V3 gym drink dispensers).
- Crop tiling: full frame + 6 overlapping square tiles per frame,
  score = 0.5*full + 0.5*best tile. Q08 fixed to V3@15s; Q01–Q05
  no regression. `comparison_stage2.jpg` shows before/after frames.
- Rejected variants (tested): aspect-distorting 2x2 tiles regressed
  Q01/Q05; pure tile-max inflated scores.
- Added `test_retrieval.py` (3 tests). Index 3.26 MB, indexing
  308.3s CPU, warm query 93 ms/query.

## Stage 3 — Negative queries and research
- Queries extended to Q01–Q20 (V1–V4). Baseline saved:
  `answers_baseline_stage3.json`, `contact_sheet_baseline_stage3.jpg`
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
  baseline on `Q01`–`Q24` to `answers_baseline_stage4.json` and
  `contact_sheet_baseline_stage4.jpg`.
- Added `parse_temporal()` + `clean_cond()` + `apply_temporal()` in `main.py`
  for leading/trailing `before`/`after` window scoring (`Q23` fixed from
  `V1@39.0s` to `V4@8.0s`).
- Capped `counterfactuals(..., limit=4)` for a `3.13×` warm median speedup
  (`160.7 ms` → `51.4 ms/query`, `p95` `374.3 ms` → `63.5 ms/query`).
- Updated `cmd_contact_sheet()` to read `candidate_video_id`/`candidate_time_s`
  from `answers_debug.json` and generated `contact_sheet_stage4.jpg`.
- Added `REPORT_STAGE4.md` and `test_parse_temporal_and_event_order()`
  (`7 tests passed`).
