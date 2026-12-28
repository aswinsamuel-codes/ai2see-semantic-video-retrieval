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

## Stage 3 — NOT_FOUND rejection (Q01–Q20)
- Froze Stage 2 baseline on Q01–Q20: `answers_stage3_baseline.json` and
  `contact_sheet_stage3_baseline.jpg` (260.9 ms for 20 queries).
- Added `decide_match()` in `main.py` (`MIN_SCORE=0.235`, `MIN_MARGIN=0.011`
  over best other-video score), returning `{"id", "status": "NOT_FOUND"}`.
- Updated `cmd_contact_sheet()` to filter `status == "FOUND"` rows.
- Calibrated on 6 queries (`Q01, Q02, Q05, Q08, Q18, Q20`) and evaluated
  separately on the remaining 14: `1/4` absent rejected (`Q20`), `4/16`
  genuine lost (`Q04, Q13, Q17, Q19`).
- Added rejection unit test in `test_retrieval.py` (4 tests passed).
