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
  added `test_search_matches_committed_answers()` in `tests/test_retrieval.py`
  (`6 tests passed`).

## Stage 4
- **Instruction:** Freeze Stage 3 baseline on `Q01`–`Q24`, add temporal
  event-order scoring across neighbouring frames, benchmark cold/warm
  median & p95 across 3 passes, and deliver one measured speedup.
- **Check I ran:** Inspected `artifacts/visual/contact_sheet_baseline_stage4.jpg`: `Q23`
  ("After bending down over a black bag, show the customer upright
  again...") hit `V1@39.0s` (wrong video) because `clean_query()` did
  not parse leading `After` clauses. Baseline 3-pass warm latency was
  `160.7 ms/query` median (`p95=374.3 ms`) due to ~25 counterfactual
  probes per query.
- **Decision:** Added `parse_temporal()` + `apply_temporal()` (`20 s`
  window, `0.25` weight) which moved `Q23` to `V4@8.0s`, capped
  `counterfactuals(..., limit=4)` (`51.4 ms/query` median, `p95=63.5 ms`,
  `3.13×` speedup), regenerated `artifacts/visual/contact_sheet_stage4.jpg` with
  `--candidates answers_debug.json`, and wrote `docs/REPORT_STAGE4.md`.

## Stage 4 Visual Audit & Two-Stage Grounding Upgrade (awaiting review)
- **Instruction:** Audit full-resolution frames for concrete localization and
  false-`NOT_FOUND` failures (`Q07, Q04, Q15, Q02, Q08/Q10/Q12, Q22`), run a
  1-video pilot within CPU/8 GB RAM limits, replace coarse tile localization
  with open-vocabulary detection + crop color verification, fix temporal/blank-wall
  biases, render `artifacts/visual/contact_sheet_stage4_grounded.jpg` with zoom insets, and
  benchmark cold vs warm cache without committing yet.
- **Check I ran:** Inspected raw 1920x1080 frames (`V2_55s, V1_19s, V4_27s,
  V2_16s/18s/20s, V3_07s/15s/51s, V4_08s`). Piloted `ViT-B/32` 7v vs 9v
  (`23.8s` vs `24.3s`/vid) and `yolov8s-worldv2` (`718 MB` peak RAM; HF CDN
  500/502 blocked `clip-vit-base-patch16`/`owlvit-base-patch32`). Visually
  audited every frame and zoom inset in `artifacts/visual/contact_sheet_stage4_grounded.jpg`.
- **Decision:** Implemented `retrieval/` (`query_parser.py`, `color_verify.py`,
  `verifier.py`, `grounding_sheet.py`) with `4x2+full` `float16` indexing and
  two-pass YOLO-World v2 grounding. Rescued `Q07` (exact red fire hydrant
  `V2@55.0s`, `red=38.5%`), `Q04` (exact pink bench `V1@22.0s`, `pink=34.0%`),
  `Q02` (foreground bus `V2@15.0s`), `Q17` (handbag `V1@39.0s`), `Q22` (`V2@15.0s`),
  and kept `4/4` absent (`Q14, Q16, Q18, Q20`) rejected. Left remaining misses
  (`Q11` `V1@26s`, `Q15` `V4@27s`, `Q23` `V1@26s`) un-tuned and documented
  honestly. Follow-up: tightened `after X is gone` anchor-presence gate
  (`v_peak < g_max - 0.025` when `g_std >= 0.010`) after visual review flagged
  `Q05` landing in gym `V3@50s` — moved `Q05` back to parking lot `V2@52.0s`
  (`person 0.83`). Added `docs/QUESTIONS_BY_STAGE.md`. Not committed or pushed yet.

## Stage 4 Strict Audit & Subject-First Grounding Pass v2 (awaiting review)
- **Instruction:** After a strict zero-shortcuts 5-axis visual audit exposed
  that grounded v1 scored only `11 / 24 EXACT`, implement Priorities 1+2+4+5+
  lightweight Priority 3 in one generalizable pass on top of the existing
  `index/` (zero hardcoding, zero query-specific decoy prompts), re-run
  `search`/`benchmark.py`/`pytest`, visually audit after-crops, and wait for
  approval before deleting `_strict_audit/`, committing, or pushing.
- **Check I ran:** Verified `query_parser.py` on `Q01`–`Q24` (fixed comma split
  so `Q11` parses torso color `['black']`, not `['black', 'green']`). Fixed Pass 2
  `ev_row` leakage, `set_vocabulary()` thrashing, cached `conf` filtering, and
  `support_dets` reuse. First run hit `15 / 24 EXACT` and caught 3 general bugs
  (`Q04` loose `800px` `on` check, `Q14`/`Q23` low-Stage-A cross-video hijack,
  `Q22` hard-reject on occluded `in_front_of` landmark) plus `Q19` `wearing`
  association; fixed all three generically and re-ran. Visually inspected
  `_strict_audit/after_crops/` under the exact 5-axis rubric and ran
  `benchmark.py` (`1277.1 MB` peak RAM, cold `4675.3 ms/q` median, warm
  `1423.8 ms/q` median).
- **Decision:** Kept the v2 pipeline (`18 / 24 EXACT`, `2 RIGHT_CLIP_WRONG_BOX`,
  `2 WRONG_TIME`, `2 WRONG_CLIP`, `0 FALSE_POS`, `0 FALSE_NEG`; `4/4` absent
  rejected). Flipped `Q06, Q08, Q10, Q12, Q15, Q21, Q24` to `EXACT` with no
  false-positive regressions (`Q04` seated pink-bench person, `Q14` scene-gated).
  Left honest remaining misses (`Q09, Q11, Q13, Q19, Q22, Q23`) documented rather
  than weakening thresholds. Expanded `tests/test_retrieval.py` to 15 tests.
## Stage 4 Component-Level Caching & Final Lock-In
- **Instruction:** Stop tuning retrieval/ranking logic (lock in `18 / 24 EXACT`,
  byte-for-byte `answers.json` SHA-256), add component-level caches only
  (YOLO-World vocab text features + CLIP crop embeddings), re-benchmark, run
  `pytest -v`, delete `_strict_audit/`, verify clean tracked files, commit on
  `main`, and push.
- **Check I ran:** Added `_vocab_feat_cache` (in-memory `txt_feats.detach().clone()`)
  and `index/crop_cache.npz` (keyed by `video_id|round(time_s,2)|x1|y1|x2|y2|model_id`).
  Initial `float16` disk cache failed reload parity (`RUN2 match=False`), so
  switched disk storage to `float32` (`921.5 KiB`, gitignored), restoring
  bit-exact SHA-256 parity (`A4D74B70D50318484E0F889E93B942BB73EAACE7B7F329A7B79014D4B1ED5ECB`).
  Re-ran `benchmark.py`: peak RAM `1145.9 MB`; cold unseen `4483.5 ms/q` median
  (`9427.0 ms` p95, `120545.4 ms` list); warm 3-pass `13.9 ms/q` median
  (`199.2 ms` p95, `1773.1 ms` avg list).
- **Decision:** Locked in `18 / 24 EXACT` (`0 FALSE_POS`, `0 FALSE_NEG`, `4/4`
  absent rejected) with `102×` warm median speedup (`1423.8 -> 13.9 ms/q`) and
  zero ranking drift. Removed `_strict_audit/` before committing and pushing.
