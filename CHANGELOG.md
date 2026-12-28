# Changelog

## Stage 1 — Semantic video retrieval baseline
- `main.py index`: 1 fps sampling, CLIP `openai/clip-vit-base-patch32`
  frame embeddings saved to `embeddings.npz` + `index.json`.
- `main.py search`: separate process, loads saved index, cosine
  similarity over all frames, one answer per query.
- `main.py contact-sheet`: best frame per query with id/timestamp/score.
- Query cleaning (strip "Find/Show" + trailing temporal clause) after
  Q05 verification failure showed CLIP matching the bus in
  "...after the bus ... are gone" (V2@19s → corrected V2@52s).
- Results: 5/5 queries visually verified on contact sheet.
