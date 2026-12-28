# AI2SEE Stage 4 Report — Repeated Search & Temporal Ordering

## 1. Index & System Metrics (`V1`–`V4`, CPU)
- **Model:** `openai/clip-vit-base-patch32` (512-d L2-normalised embeddings)
- **Indexed frames:** `240` frames (`1680` views = `240 × 7` views/frame @ 1 fps)
- **Index build time:** `147.47 s` on `cpu`
- **On-disk index size:** `3268.0 KiB` (`embeddings.npz` + `index.json`)

## 2. Latency Benchmark (Baseline Stage 3 vs Final Stage 4, Q01–Q24)
Both runs used the same CPU, same `index/`, same `queries.json` (`Q01`–`Q24`), and same 7-view tiling policy. Warm measurements were taken across **3 full passes** (`72` individual query executions) after **1 warm-up pass**. Model weights (`openai/clip-vit-base-patch32`) and `index/` were loaded once before the timed warm passes; no query-result caching was used across passes. Feature extraction (`embed_texts` for event, temporal condition, adjective-stripped, and counterfactual probes), `aggregate_scores_batch`, temporal windowing, and `is_rejected` are all included in every query timing.

| Metric | Baseline (Stage 3) | Final (Stage 4) | Speedup |
|---|---:|---:|---:|
| Cold start (model + index load + 24 queries) | `7653.4 ms` | `5318.6 ms` | `1.44×` |
| Warm median (per query, 3 passes) | `160.7 ms` | **`51.4 ms`** | **`3.13×`** |
| Warm p95 (per query, 3 passes) | `374.3 ms` | **`63.5 ms`** | **`5.89×`** |
| Warm pass total (24 queries avg) | `4434.4 ms` | **`1207.1 ms`** | **`3.67×`** |

**Measured improvement & trade-off:** Capping `counterfactuals()` from ~25 colour/object swaps per query to `limit=4` diverse probes (up to 2 colour + 2 object swaps) cut warm query median latency by `3.13×` and p95 by `5.89×` while keeping all `4/4` absent rejections (`Q14, Q16, Q18, Q20`) intact. Trade-off: fewer counterfactuals slightly alters `cf_margin` on borderline queries (e.g. `Q22` `cf_margin` moved from `-0.001` to `+0.000`, still `< 0.002`).

## 3. Temporal Event-Order Scoring (`parse_temporal` + `apply_temporal`)
- Queries with `before`/`after` (both leading `"After <cond>, show <event>"` and trailing `"<event> before/after <cond>"`) are decomposed into `(event, relation, cond)`.
- For each candidate frame `t` in video `v`, `apply_temporal()` checks a `20 s` neighbouring 1 fps window (`[t-20, t-1]` for `after`, `[t+1, t+20]` for `before`) and adds `0.25 * bonus` to the event score.
- Results on temporal queries: `Q05` (`V2@55.0s`, `0.2551`), `Q22` (candidate `V2@17.0s`, `0.280`), `Q23` (`V4@8.0s`, `0.2339`), `Q24` (`V3@51.0s`, `0.3221`).

## 4. Two Timestamped Failure Analyses
1. **Q23 (`V1@39.0s` → fixed to `V4@8.0s`):**
   - *Query:* `"After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."`
   - *Failure in baseline:* `clean_query()` only split trailing `after/before/when` clauses, leaving `"After bending down over a black bag,"` in the prompt; CLIP matched `"black bag"` in the waiting room (`V1@39.0s`).
   - *Fix:* `parse_temporal()` extracts leading `After <cond>, show <event>` clauses so `V4@8.0s` (snack table) wins with temporal support from `bending down over a black bag`.
2. **Q22 (`V2@17.0s`, false `NOT_FOUND` rejection):**
   - *Query:* `"Show the bus crossing in front of the orange lift, before the cyclist appears."`
   - *Failure:* Temporal scoring correctly surfaced `V2@17.0s` (`score=0.280`, boosted by `+0.0154` from the cyclist appearing later in `[18s..37s]`). However, `is_rejected()` marked it `NOT_FOUND` (`color_diff=-0.009`, `cf_margin=+0.000 < 0.002`) because stripping `"orange"` from `"orange lift"` slightly raised CLIP's score. Kept as a documented limitation without per-query hardcoding.

## 5. AI Collaboration Decision
- **Accepted with change:** The AI proposed capping counterfactual probes and using a 4-feature logistic regression for rejection. Based on 5-fold CV (`F1=0.291`) and `Q14` (`0.3047`) passing the linear model, we **rejected** the linear classifier and **kept** the non-compensatory `color_diff` + `cf_margin` gate while **accepting** the `limit=4` counterfactual cap (`3.13×` warm median speedup).
