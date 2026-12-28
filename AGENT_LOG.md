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

## Stage 3
- **Instruction:** Save baseline on Q01–Q20, inspect new queries,
  add NOT_FOUND rejection with calibration/evaluation split.
- **Check I ran:** Baseline contact sheet — Q14 absent cyclist
  scored 0.305, above most genuine queries, so a score threshold
  cannot work. Tested z-score/margin, CLIP counterfactual swaps,
  and SigLIP sigmoid probabilities (near zero for genuine detailed
  queries; rejected that approach).
- **Decision:** Colour/adjective-strip diff + counterfactual margin
  gate, thresholds grid-searched on Q01–Q13 + 25 synthetic absent
  swaps only. Held-out Q14–Q20: 4/4 absent rejected, Q17 genuine
  lost, Q15 kept with wrong frame (documented, not hand-edited).
  Contact sheet regenerated with green FOUND / red NOT_FOUND marks.
- **Follow-up:** Drew the best-tile square on every contact-sheet
  frame (re-embedding queries against the saved index to find the
  winning tile at each chosen frame) and verified visually that all
  20 frames show a labelled square; documented as tile-region
  localisation, not detector output.

## Phase 0 / Phase 1 / Phase 3 Hardening
- **Instruction:** Reconcile `answers.json` with docs, evaluate a
  learned rejection classifier on an expanded calibration set with
  an audit trail, and batch rejection probes to cut query latency.
- **Check I ran:** Re-ran `main.py search` against committed `index/`
  and `queries.json` and diffed against `answers.json`: byte-for-byte
  match (`13/16` genuine kept, `Q04/Q07/Q17` lost, `4/4` absent
  rejected). Any earlier mismatch between docs and outputs came from
  comparing thresholds calibrated against an earlier `aggregate_scores`/
  probe list before the final `REJECT_COLOR_DIFF`/`REJECT_CF_MARGIN`
  commit. Evaluated balanced 5-fold CV logistic regression on `Q01–Q13`
  + 66 synthetic colour/object/location swaps (`Precision=0.190,
  Recall=0.615, F1=0.291`): linear `raw_score` weighting let `Q14`
  (`0.3047`) pass while losing `Q05`/`Q08`. Benchmarked deduplicated
  batched probe embedding + vectorised `aggregate_scores_batch` +
  7-view per-frame `cf_max` (`5455.6 ms` → `4013.1 ms` for 20 queries).
- **Decision:** Kept the non-compensatory `color_diff` + `cf_margin`
  gate, kept the vectorised/batched `cmd_search` (`answers.json`
  unchanged), added `answers_debug.json` per-query audit logging, and
  added `test_search_matches_committed_answers()` in `test_retrieval.py`
  (`6 tests passed`).

## Stage 4
- **Instruction:** Freeze Stage 3 baseline on `Q01`–`Q24`, add temporal
  event-order scoring across neighbouring frames, benchmark cold/warm
  median & p95 across 3 passes, and deliver one measured speedup.
- **Check I ran:** Inspected `contact_sheet_baseline_stage4.jpg`: `Q23`
  ("After bending down over a black bag, show the customer upright
  again...") hit `V1@39.0s` (wrong video) because `clean_query()` did
  not parse leading `After` clauses. Baseline 3-pass warm latency was
  `160.7 ms/query` median (`p95=374.3 ms`) due to ~25 counterfactual
  probes per query.
- **Decision:** Added `parse_temporal()` + `apply_temporal()` (`20 s`
  window, `0.25` weight) which moved `Q23` to `V4@8.0s`, capped
  `counterfactuals(..., limit=4)` (`51.4 ms/query` median, `p95=63.5 ms`,
  `3.13×` speedup), regenerated `contact_sheet_stage4.jpg` with
  `--candidates answers_debug.json`, and wrote `REPORT_STAGE4.md`.
