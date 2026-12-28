# AI2SEE Stage 4 Report — Two-Stage Retrieval, Grounding & Benchmarks

## 1. Hardware, Pilot & Model Selection
- **Host:** CPU-only (`AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`, `12` logical cores, `7.34 GB` RAM)
- **Stage A Pilot (1 video `V2`, 60 frames):**
  - `openai/clip-vit-base-patch32` `3x2+full` (7v, `s=0.75`): `load=3.4s`, `1-vid=23.8s`, `proj-4vid=95s`, `peakRAM=995 MB`
  - `openai/clip-vit-base-patch32` `4x2+full` (9v, `s=0.55`): `load=3.2s`, `1-vid=24.3s`, `proj-4vid=97s`, `peakRAM=1133 MB`
  - `openai/clip-vit-base-patch16` & `google/owlvit-base-patch32`: HF CDN returned intermittent 500/502 errors during download (~600 MB each), whereas `yolov8s-worldv2.pt` (24.7 MB) ran cleanly at `718 MB` peak RAM.
- **Selected Pipeline (Subject-First Two-Stage Grounding Pass):**
  - **Stage A:** `openai/clip-vit-base-patch32`, `4x2+full` overlapping square tiles (`scale=0.55`, 9 views/frame @ 1 fps), blank-wall texture weighting, `float16` L2-normalized embeddings, per-video diverse candidate pool (global Top-4 + top-1 per missing video, capped `<= 8`), and spike-based temporal anchor gating (`v_spike = v_peak - v_median`).
  - **Stage B:** `yolov8s-worldv2` (`imgsz=1280`) prompted strictly with generically parsed subject-first noun phrases (`retrieval/query_parser.py`, zero container fallbacks), two-level support-ROI fallback for small tabletop items (`retrieval/verifier.py`), fixed query-independent generic CLIP crop contrast verification, upper-body HSV/CIELAB checks (`retrieval/color_verify.py`), spatial co-occurrence verification (`on`, `wearing`, `left_of`, soft `in_front_of`/`behind`), lightweight `[t-1s, t, t+1s]` ROI motion centroid delta, and a Stage A scene gate (`SCENE_GATE_MARGIN=0.035`).
  - **Methodology & calibration honesty:** Initial Stage 3 rejection calibration used `Q01`–`Q13` plus synthetic absent swaps. This Stage 4 v2 subject-first upgrade was motivated by a strict read-only visual audit of `Q01`–`Q24` that found grounded v1 scored only `11 / 24 EXACT`. Every fix is strictly generalizable (zero hardcoded clip IDs, coordinates, timestamps, query strings, or query-specific decoy prompt lists). The evaluation clips also have `V1`/`V2` filenames flipped relative to `CREDIT.txt` (`V1.mp4` is the indoor waiting area, `V2.mp4` is the parking lot).

## 2. Final Index & Latency Metrics (`benchmark.json`, `Q01`–`Q24`)
| Metric | Stage 3 Baseline (7v, float32, CLIP-only) | Stage 4 v2 (no new caches) | Stage 4 v2 (+component caches) |
|---|---:|---:|---:|
| Frames / Views | `240` / `1680` | `240` / `2160` | `240` / `2160` |
| Index build time (CPU) | `147.47 s` | `149.35 s` *(reused)* | `149.35 s` *(reused)* |
| On-disk index size | `3268.0 KiB` | `2236.9 KiB` (`-31.6%`) | `2236.9 KiB` *(+`921.5 KiB` `crop_cache.npz`)* |
| Peak RAM (search) | — | `1277.1 MB` | **`1145.9 MB`** |
| Cold load (CLIP + index + detector) | — | `3486.6 ms` | `3489.8 ms` |
| Cold unseen (`0` cache) median / p95 | `160.7 ms` / `374.3 ms` *(warm)* | `4675.3 ms` / `13104.6 ms` *(list: `149691.6 ms`)* | **`4483.5 ms` / `9427.0 ms`** *(list: `120545.4 ms`)* |
| Warm repeated (3 passes, 72 runs) median / p95 | `160.7 ms` / `374.3 ms` | `1423.8 ms` / `7717.3 ms` *(avg list: `63341.6 ms`)* | **`13.9 ms` / `199.2 ms`** *(avg list: **`1773.1 ms`**, `102×` median speedup)* |

**Caching disclosure (component-level only, no query→answer cache):** Warm repeated passes keep models loaded once and cache probe text embeddings (in-memory), YOLO-World vocabulary text features (in-memory `_vocab_feat_cache`), decoded BGR frames, per-frame YOLO-World detections, and normalized `float32` CLIP crop embeddings (in-memory + gitignored `index/crop_cache.npz`, kept `float32` rather than `float16` because `float16` quantization shifted `answers.json` SHA-256 whereas `float32` preserved bit-exact parity `A4D74B70...`). Cold unseen passes clear every cache before running (`load_disk_cache=False`).

## 3. Strict 5-Axis Visual Audit (`Q01`–`Q24`, Before vs. After)
Grading rule: `EXACT` requires ALL 5 axes to pass (right clip, right moment/action frame, tight box on requested primary subject/item—not a nearby chair/table/SUV—attributes confirmed in crop, temporal order satisfied).

| Verdict | Grounded v1 (before) | Subject-First v2 (after) |
|---|---:|---:|
| **`EXACT`** | `11 / 24` | **`18 / 24`** (`+7`) |
| `RIGHT_CLIP_WRONG_BOX` | `6 / 24` | `2 / 24` (`Q09`, `Q19`) |
| `WRONG_TIME` | `4 / 24` | `2 / 24` (`Q13`, `Q22`*) |
| `WRONG_CLIP` | `3 / 24` | `2 / 24` (`Q11`, `Q23`) |
| `FALSE_POS` / `FALSE_NEG` | `0 / 0` | **`0 / 0`** (`4/4` absent rejected, `20/20` present found) |

*\*`Q22` remained at `V2@15.0s` (`bus 0.81`); v1 had leniently counted it `EXACT`, whereas strict re-checking confirmed the orange lift is still unobstructed at `15s` (true crossing in front of the lift is `V2 [18–21s]`).*

- **7 genuine flips to `EXACT`:** `Q06` (`V1@57s`, exact camo backpack + cyan black bench), `Q08` (`V3@8s`, exact silver drink dispenser + cyan table), `Q10` (`V3@11s`, exact red-top person + cyan chair), `Q12` (`V3@53s`, light-blue person reaching + cyan drink/table), `Q15` (`V1@28s`, exact freestanding sign on slim pole beside pale wall), `Q21` (`V2@49s`, exact dark-clothed pedestrian + cyan red SUV), `Q24` (`V3@51s`, dark-clothed person walking left toward drinks table).
- **Retained `EXACT`:** `Q01, Q02, Q03, Q04` (snapped back onto pink-bench seated person via overlap `on` check), `Q05, Q07` (exact red fire hydrant `red=38.5%`), `Q14` (`NOT_FOUND` via Stage A scene gate), `Q16, Q17` (minor note: cyan `bench` anchor hit adjacent bench), `Q18` (`NOT_FOUND`), `Q20` (`NOT_FOUND`).

## 4. Honest Remaining Failure Analyses
1. **`Q09` (`V4@21.0s`, `RIGHT_CLIP_WRONG_BOX`) & `Q19` (`V4@51.0s`, `RIGHT_CLIP_WRONG_BOX`):** On `Q09`, the Level 2b CLIP 2x2 sub-tile ROI captures the orange snack packets on the folding table, but the box is loose (extends upward into empty hallway). On `Q19`, the timestamp is the exact exchange peak (`51s`), but YOLO-World hallucinated `sunglasses` on the back of the grey-shirt man's head (seller), pulling the primary `person` box off the customer wearing dark sunglasses.
2. **`Q11` (`V1@26.0s`, `WRONG_CLIP`), `Q23` (`V3@59.0s`, `WRONG_CLIP`), `Q13` (`V4@40.0s`, `WRONG_TIME`), `Q22` (`V2@15.0s`, `WRONG_TIME`):** `Q11` and `Q23` reflect fine multi-attribute/action binding limitations across `V1`/`V3`/`V4` (`Q11` matches a standing black-hoodie man by the `V1` ATM without verifying `green shoes`/`high bun`; `Q23` lands on gym `V3` instead of hallway `V4`). `Q13` scored `blue=89.0%` on a grey-shirt man at `V4@40s` (likely cool-lighting/low-saturation hue bleed into the HSV `blue` mask) instead of the blue-shirt woman rising at `10–11s`. `Q22` peaked at `V2@15s` pre-lift rather than `[18–21s]` during the crossing/occlusion in front of the orange lift. Minor parser note: on `Q18` (`NOT_FOUND`), `locker-lined` was kept as a modifier alongside `yellow motorcycle helmet`.
