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
