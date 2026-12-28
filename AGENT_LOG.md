# Agent log

- **Instruction given to the coding agent:** Build the Stage 1 baseline —
  `index`/`search` CLI, CLIP embeddings at 1 fps, saved index, answers,
  contact sheet — then run it on the two supplied clips and visually
  verify every answer frame before reporting.
- **Check I ran:** Inspected the generated contact sheet frame by frame.
  Q01–Q04 showed the requested evidence; Q05 ("pedestrian ... after the
  bus and bicycle are gone") returned V2@19s, a frame dominated by the
  bus. I then tested the hypothesis that CLIP matches the nouns in the
  temporal clause by re-searching the saved index with the clause
  removed — top hit moved to V2@52s, a real pedestrian frame, and
  paraphrases agreed on the same window.
- **Decision from that check:** Added generic query cleaning (strip
  imperative prefix + trailing after/before/when clause) in
  `clean_query()`, re-ran search, and re-verified all five frames on a
  fresh contact sheet (5/5). No answers were hand-edited or hardcoded.
