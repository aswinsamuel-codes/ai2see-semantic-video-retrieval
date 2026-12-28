# Agent log

- **Instruction given to the coding agent:** Build the Stage 1 baseline —
  `index`/`search` CLI, CLIP embeddings at 1 fps, saved index, answers,
  contact sheet — then run it on the two supplied clips and visually
  verify every answer frame before reporting.
- **Check I ran:** Inspected the generated contact sheet frame by frame.
  Q01–Q04 showed the requested evidence; Q05 ("pedestrian ... after the
  bus and bicycle are gone") returned V1@19s, a frame dominated by the
  bus. I then tested the hypothesis that CLIP matches the nouns in the
  temporal clause by re-searching the saved index with the clause
  removed — top hit moved to V1@52s, a real pedestrian frame, and
  paraphrases agreed on the same window.
- **Decision from that check:** Added generic query cleaning (strip
  imperative prefix + trailing after/before/when clause) in
  `clean_query()`, re-ran search, and re-verified all five frames on a
  fresh contact sheet (5/5). No answers were hand-edited or hardcoded.

## Stage 2
- **Instruction:** Run frozen baseline on Q01–Q13 across V1–V4 first,
  inspect a miss, then improve small-object retrieval and compare.
- **Check I ran:** Baseline contact sheet — Q08 returned V2@44s
  (waiting area, no dispensers/gym). Inspected V3 frames: dispensers
  are a tiny table at the left edge, erased by 224px whole-frame
  resize. Predicted crop tiling would rescue it.
- **Decision:** Implemented square crop tiling (full + 6 tiles,
  0.5/0.5 blend). First tiling attempt (distorting 2x2) regressed
  Q01/Q05 on the contact sheet, so I replaced it with undistorted
  square tiles and re-verified: Q08 fixed (V3@15s), Q01–Q05 intact.
  Q11 unchanged in both versions — left as documented uncertainty,
  no hand-editing of answers.
