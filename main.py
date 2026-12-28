#!/usr/bin/env python3
"""Semantic video retrieval (AI2SEE Stage 4: subject-first two-stage grounding).

Stage A (index & candidate retrieval):
  Sample each video at 1 fps, extract full frame + 4x2 overlapping square
  edge-covering tiles (9 views/frame, side = 55% of min(w, h)), embed with
  CLIP (openai/clip-vit-base-patch32), L2-normalise, and save float16
  embeddings + per-tile texture metadata to disk.

Stage B (search & grounded verification):
  1. Subject-first generic query parsing (retrieval.query_parser): keeps the
     grammatical subject as primary target, extracts support surfaces,
     co-occurrence landmarks + spatial relations, attributes/patterns, and
     motion cues (zero hardcoding).
  2. Per-video diverse candidate pool (global Top-4 + top-1 per remaining
     video, capped at <= 8) with spike-based temporal anchor gating.
  3. Two-level small-target ROI localization + CLIP zero-shot crop semantics
     against a fixed query-independent generic contrast bank + HSV/CIELAB
     color verification (upper-body sub-crop for person clothing colors).
  4. Lightweight [t-1s, t, t+1s] ROI foreground motion centroid delta for
     verb/transition cues (left, right, up, down, interact).
  5. Rebalanced reranker keeping normalized Stage A similarity primary with
     bounded adjustments, logging every term to answers_debug.json while
     keeping answers.json strictly schema-compliant.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from retrieval.grounding_sheet import render_grounded_sheet
from retrieval.query_parser import (
    ALL_ADJECTIVES as ADJECTIVES,
    COLORS,
    clean_cond,
    parse_query,
    parse_temporal,
)

MODEL_ID = "openai/clip-vit-base-patch32"
SAMPLE_FPS = 1.0
BATCH = 32
GRID_COLS = 4
GRID_ROWS = 2
TILE_SCALE = 0.55
VIEWS_PER_FRAME = GRID_COLS * GRID_ROWS + 1
TOP_K = 4
MAX_POOL = 8
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

OBJECT_WORDS = [
    "cyclist", "bicycle", "bus", "sign", "handbag", "helmet",
    "sunglasses", "backpack", "hydrant", "dispensers", "packets",
    "bench", "benches", "table", "chair", "chairs", "person",
    "pedestrian", "top", "shirt", "jacket", "shoes", "bag",
    "drinks", "area",
]

# Legacy CLIP-only fallback thresholds (calibrated on Q01-Q13 + synthetic swaps).
REJECT_COLOR_DIFF = -0.004
REJECT_CF_MARGIN = 0.002

# Stage B grounding gates & rebalanced weights (strictly general, no query tuning).
MIN_DET_CONF = 0.015
MIN_CROP_CLIP_MARGIN = -0.028
DET_RERANK_WEIGHT = 0.06
COLOR_RERANK_BONUS = 0.03
COLOR_MISMATCH_PENALTY = 0.08
COOCCUR_BONUS = 0.035
COOCCUR_MISS_PENALTY = 0.05
SCENE_GATE_MARGIN = 0.035
TEXTURE_FLOOR = 0.30


def load_model(device: str):
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor


def normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@torch.no_grad()
def embed_images(model, processor, images, device: str, dtype=np.float32) -> np.ndarray:
    out = []
    for i in range(0, len(images), BATCH):
        batch = images[i:i + BATCH]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        out.append(feats.cpu().numpy().astype(np.float32))
    return normalise(np.concatenate(out, axis=0)).astype(dtype)


@torch.no_grad()
def embed_texts(model, processor, texts, device: str) -> np.ndarray:
    inputs = processor(text=texts, return_tensors="pt", padding=True,
                       truncation=True).to(device)
    feats = model.get_text_features(**inputs)
    if not isinstance(feats, torch.Tensor):
        feats = feats.pooler_output
    return normalise(feats.cpu().numpy().astype(np.float32))


def sample_frames(path: Path, fps: float = SAMPLE_FPS):
    """Yield (time_s, PIL image) at `fps`, timestamps from clip start."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / native_fps if total else 0.0
    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        yield round(t, 3), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t += 1.0 / fps
    cap.release()


def tile_views(img: Image.Image, cols: int = GRID_COLS, rows: int = GRID_ROWS,
               scale: float = TILE_SCALE):
    """Full frame + overlapping square tiles (default 4 cols x 2 rows)."""
    w, h = img.size
    side = int(min(w, h) * scale)
    xs = [0] if cols == 1 else [int(round(i * (w - side) / (cols - 1))) for i in range(cols)]
    ys = [0] if rows == 1 else [int(round(i * (h - side) / (rows - 1))) for i in range(rows)]
    views = [("full", img)]
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            views.append((f"tile{r}{c}", img.crop((x, y, x + side, y + side)).resize((224, 224))))
    return views


def _tile_texture(img: Image.Image) -> float:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    std = float(gray.std())
    lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    score = 0.6 * min(1.0, std / 42.0) + 0.4 * min(1.0, np.sqrt(max(lap, 0.0)) / 18.0)
    return round(float(np.clip(score, TEXTURE_FLOOR, 1.0)), 4)


def aggregate_scores(sims_row, frames):
    full, best_tile = {}, {}
    for sim, fr in zip(sims_row, frames):
        key = (fr["video_id"], fr["time_s"])
        val = float(sim)
        if fr.get("view", "full") == "full":
            full[key] = val
        else:
            tex = float(fr.get("texture", 1.0))
            weighted = val * (0.85 + 0.15 * tex)
            best_tile[key] = max(best_tile.get(key, -1.0), weighted)
    return {
        k: 0.5 * full.get(k, best_tile.get(k, 0.0))
        + 0.5 * best_tile.get(k, full.get(k, 0.0))
        for k in set(full) | set(best_tile)
    }


def aggregate_scores_batch(sims_mat: np.ndarray, frames: list[dict],
                           alpha_tile: float = 0.5):
    keys = sorted({(fr["video_id"], fr["time_s"]) for fr in frames})
    key_to_i = {k: i for i, k in enumerate(keys)}
    full_idx = np.zeros(len(keys), dtype=np.int32)
    tile_groups: list[list[int]] = [[] for _ in range(len(keys))]
    tex_groups: list[list[float]] = [[] for _ in range(len(keys))]
    for fi, fr in enumerate(frames):
        ki = key_to_i[(fr["video_id"], fr["time_s"])]
        if fr.get("view", "full") == "full":
            full_idx[ki] = fi
        else:
            tile_groups[ki].append(fi)
            tex_groups[ki].append(float(fr.get("texture", 1.0)))
    tile_mat = np.array(tile_groups, dtype=np.int32)
    tex_mat = np.array(tex_groups, dtype=np.float32) if tex_groups and tex_groups[0] else np.ones((len(keys), 0), dtype=np.float32)
    full_s = sims_mat[:, full_idx]
    if tile_mat.size:
        tile_raw = sims_mat[:, tile_mat]
        tile_weighted = tile_raw * (0.85 + 0.15 * tex_mat[None, :, :])
        tile_s = tile_weighted.max(axis=2)
    else:
        tile_s = full_s
    return keys, (1.0 - alpha_tile) * full_s + alpha_tile * tile_s, full_idx, tile_mat


def cmd_index(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    videos_dir = Path(args.videos)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in videos_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not files:
        raise SystemExit(f"No videos found in {videos_dir}")
    model, processor = load_model(device)
    start = time.time()
    all_emb, meta = [], []
    for path in files:
        video_id = path.stem
        frames = list(sample_frames(path))
        views, view_meta = [], []
        for t, img in frames:
            for view_name, view_img in tile_views(img):
                views.append(view_img)
                tex = 1.0 if view_name == "full" else _tile_texture(view_img)
                view_meta.append({
                    "video_id": video_id,
                    "time_s": t,
                    "view": view_name,
                    "texture": tex,
                })
        emb = embed_images(model, processor, views, device, dtype=np.float16)
        all_emb.append(emb)
        meta.extend(view_meta)
        print(f"{video_id}: {len(frames)} frames x {len(views)//max(len(frames),1)} views")
    embeddings = np.concatenate(all_emb, axis=0).astype(np.float16)
    np.savez_compressed(out_dir / "embeddings.npz", embeddings=embeddings)
    index_meta = {
        "model_id": MODEL_ID,
        "device": device,
        "sample_fps": SAMPLE_FPS,
        "grid_cols": GRID_COLS,
        "grid_rows": GRID_ROWS,
        "tile_scale": TILE_SCALE,
        "embedding_dtype": "float16",
        "videos_dir": str(videos_dir.resolve()),
        "frames_processed": len({(m["video_id"], m["time_s"]) for m in meta}),
        "views_processed": len(meta),
        "views_per_frame": VIEWS_PER_FRAME,
        "embedding_dim": int(embeddings.shape[1]),
        "indexing_time_s": round(time.time() - start, 2),
        "frames": meta,
    }
    (out_dir / "index.json").write_text(json.dumps(index_meta, indent=2))
    size = sum(p.stat().st_size for p in out_dir.iterdir())
    print(f"Indexed {len(meta)} views from {len(files)} videos "
          f"in {index_meta['indexing_time_s']}s on {device}; "
          f"index size {size/1024:.1f} KiB -> {out_dir}")


def clean_query(text: str) -> str:
    return parse_temporal(text)[0]


def counterfactuals(text: str, limit: int = 4) -> list[str]:
    t = text.lower()
    out = []
    for c in COLORS:
        if re.search(rf"\b{c}\b", t):
            for c2 in ("white", "red", "blue", "yellow", "black"):
                if c2 != c:
                    out.append(re.sub(rf"\b{c}\b", c2, t))
                    if len(out) >= 2:
                        break
            break
    for o in OBJECT_WORDS:
        if re.search(rf"\b{o}\b", t):
            for o2 in ("person", "bench", "bicycle", "bus", "bag"):
                if o2 != o:
                    out.append(re.sub(rf"\b{o}\b", o2, t, count=1))
                    if len(out) >= limit:
                        break
            break
    return out[:limit]


def is_rejected(color_diff: float, cf_margin: float) -> bool:
    return color_diff < REJECT_COLOR_DIFF and cf_margin < REJECT_CF_MARGIN


def apply_temporal(ev_row: np.ndarray, cond_row: np.ndarray, rel: str,
                   gone: bool, vid_ranges: dict, window: int = 25,
                   gap: int = 2, weight: float = 0.25) -> np.ndarray:
    """Spike-based per-video temporal anchor gating + separated window bonus.

    Uses `v_spike = v_peak - v_median` so flat static background scores cannot
    spoof a transient event anchor across an entire clip.
    """
    out = ev_row.copy()
    g_std = float(np.std(cond_row))
    g_max = float(np.max(cond_row)) if len(cond_row) else 0.0
    for lo, hi in vid_ranges.values():
        c_slice = cond_row[lo:hi]
        c_med = float(np.median(c_slice))
        c_mean = float(np.mean(c_slice))
        v_peak = float(np.max(c_slice)) if len(c_slice) else 0.0
        v_spike = v_peak - c_med
        n = hi - lo

        # Reject flat/static background anchors where nothing actually spikes.
        if g_std >= 0.008 and v_spike < 0.014:
            out[lo:hi] -= 0.12
            continue
        if gone and g_std >= 0.010 and v_peak < g_max - 0.025:
            out[lo:hi] -= 0.18
            continue

        for i in range(n):
            if rel == "after":
                end = max(0, i - gap + 1)
                start = max(0, i - window)
                prior = float(np.max(c_slice[start:end])) if end > start else 0.0
                if gone:
                    bonus = max(0.0, prior - c_slice[i]) - 0.5 * max(0.0, c_slice[i] - c_mean)
                else:
                    bonus = max(0.0, prior - c_mean)
            else:  # before
                start = min(n, i + gap)
                end = min(n, i + 1 + window)
                fut = float(np.max(c_slice[start:end])) if end > start else 0.0
                bonus = max(0.0, fut - c_slice[i]) - 0.6 * max(0.0, c_slice[i] - c_mean)
            out[lo + i] += weight * bonus
    return out


def select_diverse_candidates(tot_row: np.ndarray, keys: list[tuple[str, float]],
                              top_k: int = TOP_K, max_pool: int = MAX_POOL) -> list[int]:
    """Global top-K plus top-1 candidate from every unrepresented video (capped)."""
    order = [int(i) for i in np.argsort(-tot_row)]
    chosen: list[int] = []
    chosen_set: set[int] = set()
    seen_vids: set[str] = set()

    for idx in order[:top_k]:
        chosen.append(idx)
        chosen_set.add(idx)
        seen_vids.add(keys[idx][0])

    for idx in order:
        if len(chosen) >= max_pool:
            break
        vid = keys[idx][0]
        if vid not in seen_vids and idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            seen_vids.add(vid)
    return chosen


def _read_bgr_frame(video_path: Path, time_s: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _compute_motion_score(
    video_path: Path,
    time_s: float,
    box_xyxy: list[float],
    motion_cue: str | None,
    ev_row: np.ndarray,
    ki: int,
    vid_lo: int,
    vid_hi: int,
    frame_cache: dict,
    vid_k: str,
) -> float:
    """Lightweight [t-1s, t, t+1s] ROI centroid motion + CLIP progression score."""
    if not motion_cue:
        return 0.0

    # Neighbor CLIP progression term (already indexed — zero extra inference!).
    prev_i = max(vid_lo, ki - 2)
    prog = float(ev_row[ki] - ev_row[prev_i]) if ki > vid_lo else 0.0

    def _get(t_val: float):
        if t_val < 0:
            return None
        ck = (vid_k, round(t_val, 3))
        if ck not in frame_cache:
            fr = _read_bgr_frame(video_path, t_val)
            if fr is None:
                return None
            frame_cache[ck] = fr
        return frame_cache[ck]

    f_prev = _get(max(0.0, time_s - 1.0))
    f_curr = _get(time_s)
    f_next = _get(time_s + 1.0)
    if f_curr is None:
        return 0.0

    fh, fw = f_curr.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    pad_x = max(40.0, (x1 - x0) * 0.6)
    pad_y = max(40.0, (y1 - y0) * 0.6)
    rx0, ry0 = max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y))
    rx1, ry1 = min(fw, int(x1 + pad_x)), min(fh, int(y1 + pad_y))
    if rx1 - rx0 < 12 or ry1 - ry0 < 12:
        return 0.0

    def _centroid(f_a, f_b):
        if f_a is None or f_b is None:
            return None, 0.0
        ga = cv2.cvtColor(f_a[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(f_b[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(ga, gb)
        _, mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        m = cv2.moments(mask)
        energy = float(mask.mean()) / 255.0
        if m["m00"] < 1e-3:
            return None, energy
        return (m["m10"] / m["m00"], m["m01"] / m["m00"]), energy

    c_prev, e_prev = _centroid(f_prev, f_curr)
    c_next, e_next = _centroid(f_curr, f_next)
    energy = max(e_prev, e_next)
    dx, dy = 0.0, 0.0
    if c_prev is not None and c_next is not None:
        dx = (c_next[0] - c_prev[0]) / max(1.0, rx1 - rx0)
        dy = (c_next[1] - c_prev[1]) / max(1.0, ry1 - ry0)

    if motion_cue == "left":
        raw = 0.04 * np.clip(-dx * 4.0, -0.5, 1.0) + 0.01 * min(1.0, energy * 10.0)
    elif motion_cue == "right":
        raw = 0.04 * np.clip(dx * 4.0, -0.5, 1.0) + 0.01 * min(1.0, energy * 10.0)
    elif motion_cue == "up":
        raw = 0.03 * np.clip(-dy * 5.0, -0.5, 1.0) + 0.5 * np.clip(prog, -0.02, 0.04)
    elif motion_cue == "down":
        raw = 0.03 * np.clip(dy * 5.0, -0.5, 1.0) + 0.5 * np.clip(prog, -0.02, 0.04)
    elif motion_cue == "interact":
        raw = 0.03 * min(1.0, energy * 8.0) + 0.4 * np.clip(prog, -0.02, 0.03)
    else:
        raw = 0.0
    return float(np.clip(raw, -0.02, 0.04))


def _resolve_videos_dir(args, meta: dict) -> Path | None:
    cand = getattr(args, "videos", None)
    if cand and Path(cand).exists():
        return Path(cand)
    meta_dir = meta.get("videos_dir")
    if meta_dir and Path(meta_dir).exists():
        return Path(meta_dir)
    if Path("videos").exists():
        return Path("videos")
    return None


def cmd_search(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index_dir = Path(args.index)
    meta = json.loads((index_dir / "index.json").read_text())
    embeddings = np.load(index_dir / "embeddings.npz")["embeddings"].astype(np.float32)
    queries = json.loads(Path(args.queries).read_text())
    videos_dir = _resolve_videos_dir(args, meta)
    use_grounding = (videos_dir is not None) and (not getattr(args, "no_grounding", False))

    model, processor = load_model(device)
    verifier = None
    if use_grounding:
        from retrieval.verifier import OpenVocabVerifier
        verifier = OpenVocabVerifier(
            imgsz=getattr(args, "det_imgsz", 1280),
            clip_model=model,
            clip_processor=processor,
            device=device,
            cache_dir=index_dir,
            model_id=MODEL_ID,
        )

    embed_texts(model, processor, ["warm up"], device)
    start = time.time()

    parsed = [parse_query(q["text"]) for q in queries]
    q_cleans = [pq.event_clause for pq in parsed]
    cond_texts = [pq.cond_text for pq in parsed if pq.cond_text]
    stripped_list = [pq.stripped_event or pq.event_clause for pq in parsed]
    cf_lists = [[clean_query(c) for c in counterfactuals(pq.event_clause)] for pq in parsed]

    all_texts = list(dict.fromkeys(
        q_cleans + cond_texts + stripped_list + [c for cfs in cf_lists for c in cfs]
    ))
    emb_chunks = [
        embed_texts(model, processor, all_texts[i:i + 64], device)
        for i in range(0, len(all_texts), 64)
    ]
    t_emb = np.concatenate(emb_chunks, axis=0)
    t_map = {t: i for i, t in enumerate(all_texts)}

    frames = meta["frames"]
    q_idx = [t_map[t] for t in q_cleans]
    s_idx = [t_map[t] for t in stripped_list]
    sims_q_all = t_emb[q_idx] @ embeddings.T
    keys, qs_mat, full_idx, tile_mat = aggregate_scores_batch(sims_q_all, frames)
    _, ss_mat, _, _ = aggregate_scores_batch(t_emb[s_idx] @ embeddings.T, frames)

    vid_ranges: dict[str, list[int]] = {}
    for i, (v, _) in enumerate(keys):
        if v not in vid_ranges:
            vid_ranges[v] = [i, i + 1]
        else:
            vid_ranges[v][1] = i + 1

    cond_mat = None
    if cond_texts:
        c_unique = list(dict.fromkeys(cond_texts))
        _, c_scores, _, _ = aggregate_scores_batch(
            t_emb[[t_map[t] for t in c_unique]] @ embeddings.T, frames)
        cond_mat = {t: c_scores[i] for i, t in enumerate(c_unique)}

    if verifier is not None:
        vocab: list[str] = []
        for pq in parsed:
            vocab.extend(verifier.expand_classes(pq.primary_claim))
            if pq.support_claim is not None:
                vocab.extend(verifier.expand_classes(pq.support_claim))
            for con in pq.cooccur_claims[:2]:
                vocab.extend(verifier.expand_classes(con.claim))
        vocab = list(dict.fromkeys(vocab))
        verifier.set_vocabulary(vocab)
    else:
        vocab = []

    video_files = {}
    if videos_dir is not None:
        for p in videos_dir.iterdir():
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                video_files[p.stem] = p

    frame_cache: dict[tuple[str, float], np.ndarray] = {}
    top_k = getattr(args, "top_k", TOP_K)

    # Pass 1: batched multi-query grounding on per-video diverse pool.
    q_states = []
    pass2_needed = []
    for qi, query in enumerate(queries):
        pq = parsed[qi]
        ev_row = qs_mat[qi]
        if pq.temporal_rel and pq.cond_text and cond_mat is not None:
            tot_row = apply_temporal(ev_row, cond_mat[pq.cond_text],
                                     pq.temporal_rel, pq.cond_is_gone, vid_ranges)
        else:
            tot_row = ev_row

        cand_indices = select_diverse_candidates(tot_row, keys, top_k=top_k, max_pool=MAX_POOL)
        best_ki = cand_indices[0]
        best_det = None
        best_co = None
        best_motion = 0.0
        best_score = float(tot_row[best_ki])
        best_terms: dict = {}

        if verifier is not None and pq.primary_claim is not None:
            max_base_s = float(np.max(tot_row))
            evals = []
            for ki in cand_indices:
                vid_k, ts_k = keys[ki]
                vpath = video_files.get(vid_k)
                if vpath is None:
                    continue
                if (vid_k, ts_k) not in frame_cache:
                    bgr = _read_bgr_frame(vpath, ts_k)
                    if bgr is None:
                        continue
                    frame_cache[(vid_k, ts_k)] = bgr
                bgr = frame_cache[(vid_k, ts_k)]

                det = verifier.verify_claim_on_frame(
                    bgr,
                    pq.primary_claim,
                    support_claim=pq.support_claim,
                    cache_key=f"{vid_k}@{ts_k}",
                    allow_roi=False,
                    cooccur_claims=pq.cooccur_claims,
                )
                base_s = float(tot_row[ki])
                co = None
                mot_s = 0.0
                if det is not None:
                    co = verifier.check_cooccurrence(
                        bgr, det.box, pq.cooccur_claims, cache_key=f"{vid_k}@{ts_k}"
                    )
                    v_lo, v_hi = vid_ranges[vid_k]
                    mot_s = _compute_motion_score(
                        vpath, ts_k, det.box, pq.motion_cue, ev_row, ki, v_lo, v_hi, frame_cache, vid_k
                    )
                    det_b = DET_RERANK_WEIGHT * min(1.0, det.conf)
                    crop_t = float(np.clip(0.35 * (det.clip_crop_score - 0.20) + 0.25 * det.clip_crop_margin, -0.08, 0.08))
                    col_t = (COLOR_RERANK_BONUS * det.color_score if det.color_matched else -COLOR_MISMATCH_PENALTY) if pq.primary_claim.colors else 0.0
                    co_t = 0.0
                    if co.total_count > 0:
                        co_t = COOCCUR_BONUS * co.matched_count - COOCCUR_MISS_PENALTY * (co.total_count - co.matched_count)
                    r_score = base_s + det_b + crop_t + col_t + co_t + mot_s
                    scene_ok = base_s >= max_base_s - SCENE_GATE_MARGIN
                    terms = {
                        "base_s": round(base_s, 4),
                        "det_bonus": round(det_b, 4),
                        "crop_clip_term": round(crop_t, 4),
                        "color_term": round(col_t, 4),
                        "cooccur_term": round(co_t, 4),
                        "motion_term": round(mot_s, 4),
                        "scene_ok": scene_ok,
                    }
                    # Reject low-confidence boxes failing CLIP crop semantics, wrong scenes, or missing required co-objects.
                    sem_ok = (det.conf >= 0.22) or (det.clip_crop_margin >= MIN_CROP_CLIP_MARGIN)
                    passes = scene_ok and (det.conf >= MIN_DET_CONF) and det.color_matched and sem_ok and co.required_ok
                else:
                    r_score = base_s - 0.08
                    terms = {"base_s": round(base_s, 4), "scene_ok": (base_s >= max_base_s - SCENE_GATE_MARGIN)}
                    passes = False
                evals.append((passes, r_score, ki, det, co, mot_s, terms))

            if evals:
                evals.sort(key=lambda e: (e[0], e[1]), reverse=True)
                _, best_score, best_ki, best_det, best_co, best_motion, best_terms = evals[0]
                if not evals[0][0]:
                    pass2_needed.append(qi)

        q_states.append([tot_row, cand_indices, best_ki, best_score, best_det, best_co, best_motion, best_terms])

    # Pass 2: focused single-noun + two-level support ROI check for missed rare/small items.
    if verifier is not None and pass2_needed:
        # Cache Pass 1 full-vocab detections per frame so Pass 2 never has to switch back to `vocab`.
        vocab_key = tuple(dict.fromkeys(c.strip().lower() for c in vocab if c and c.strip()))
        full_dets_cache = {
            ck[0]: dets for ck, dets in verifier._frame_cache.items() if ck[1] == vocab_key
        }
        for qi in pass2_needed:
            pq = parsed[qi]
            ev_row = qs_mat[qi]
            tot_row, cand_indices, best_ki, best_score, best_det, best_co, best_motion, best_terms = q_states[qi]
            max_base_s = float(np.max(tot_row))
            p2_evals = []
            target_classes = verifier.expand_classes(pq.primary_claim)
            if target_classes:
                verifier.set_vocabulary(target_classes)
            for ki in cand_indices[:4]:
                vid_k, ts_k = keys[ki]
                bgr = frame_cache.get((vid_k, ts_k))
                vpath = video_files.get(vid_k)
                if bgr is None or vpath is None:
                    continue
                ck_str = f"{vid_k}@{ts_k}"
                sup_dets = full_dets_cache.get(ck_str)
                det = verifier.verify_claim_on_frame(
                    bgr,
                    pq.primary_claim,
                    support_claim=pq.support_claim,
                    cache_key=ck_str,
                    focused=True,
                    allow_roi=(pq.support_claim is not None),
                    support_dets=sup_dets,
                    cooccur_claims=pq.cooccur_claims,
                )
                if det is None:
                    continue
                co = verifier.check_cooccurrence(
                    bgr, det.box, pq.cooccur_claims, cache_key=ck_str, precomp_dets=sup_dets
                )
                base_s = float(tot_row[ki])
                v_lo, v_hi = vid_ranges[vid_k]
                mot_s = _compute_motion_score(
                    vpath, ts_k, det.box, pq.motion_cue, ev_row, ki, v_lo, v_hi, frame_cache, vid_k
                )
                det_b = DET_RERANK_WEIGHT * min(1.0, det.conf)
                crop_t = float(np.clip(0.35 * (det.clip_crop_score - 0.20) + 0.25 * det.clip_crop_margin, -0.08, 0.08))
                col_t = (COLOR_RERANK_BONUS * det.color_score if det.color_matched else -COLOR_MISMATCH_PENALTY) if pq.primary_claim.colors else 0.0
                co_t = (COOCCUR_BONUS * co.matched_count - COOCCUR_MISS_PENALTY * (co.total_count - co.matched_count)) if co.total_count > 0 else 0.0
                r_score = base_s + det_b + crop_t + col_t + co_t + mot_s
                scene_ok = base_s >= max_base_s - SCENE_GATE_MARGIN
                sem_ok = (det.conf >= 0.22) or (det.clip_crop_margin >= MIN_CROP_CLIP_MARGIN)
                passes = scene_ok and (det.conf >= MIN_DET_CONF) and det.color_matched and sem_ok and co.required_ok
                terms = {
                    "base_s": round(base_s, 4),
                    "det_bonus": round(det_b, 4),
                    "crop_clip_term": round(crop_t, 4),
                    "color_term": round(col_t, 4),
                    "cooccur_term": round(co_t, 4),
                    "motion_term": round(mot_s, 4),
                    "scene_ok": scene_ok,
                }
                p2_evals.append((passes, r_score, ki, det, co, mot_s, terms))
            if p2_evals:
                p2_evals.sort(key=lambda e: (e[0], e[1]), reverse=True)
                top_p2 = p2_evals[0]
                if top_p2[0] or best_det is None or (top_p2[3].combined > best_det.combined):
                    q_states[qi] = [tot_row, cand_indices, top_p2[2], top_p2[1], top_p2[3], top_p2[4], top_p2[5], top_p2[6]]

    answers, debug_rows = [], []
    for qi, query in enumerate(queries):
        pq = parsed[qi]
        ev_row = qs_mat[qi]
        tot_row, _, best_ki, chosen_score, chosen_det, chosen_co, chosen_motion, terms = q_states[qi]

        video_id, time_s = keys[best_ki]
        ev_score = float(ev_row[best_ki])
        color_diff = ev_score - float(np.max(ss_mat[qi]))

        cfs = cf_lists[qi]
        if cfs:
            cf_embs = t_emb[[t_map[c] for c in cfs]]
            v_idx = np.concatenate(([full_idx[best_ki]], tile_mat[best_ki]))
            cf_sims = cf_embs @ embeddings[v_idx].T
            cf_frame = 0.5 * cf_sims[:, 0] + 0.5 * cf_sims[:, 1:].max(axis=1)
            cf_margin = ev_score - float(np.max(cf_frame))
        else:
            cf_margin = 0.0

        tile_indices = tile_mat[best_ki]
        best_tile_name = ""
        if tile_indices.size:
            local_t = int(np.argmax(sims_q_all[qi, tile_indices]))
            best_tile_name = frames[int(tile_indices[local_t])].get("view", "")

        score_pct = float(np.mean(tot_row <= tot_row[best_ki]))
        score_z = float((tot_row[best_ki] - tot_row.mean()) / max(tot_row.std(), 1e-6))

        if verifier is not None and pq.primary_claim is not None:
            noun = pq.primary_claim.noun
            colors = pq.primary_claim.colors
            scene_ok = bool(terms.get("scene_ok", True))
            max_base_s = float(np.max(tot_row))
            if not scene_ok:
                rejected = True
                reason = f"best detected '{noun}' failed Stage A scene gate (base={terms.get('base_s', 0):.3f} < max={max_base_s:.3f}-{SCENE_GATE_MARGIN:.3f})"
            elif chosen_det is None or chosen_det.conf < MIN_DET_CONF:
                rejected = True
                best_c = f"{chosen_det.conf:.3f}" if chosen_det else "none"
                reason = f"'{noun}' not detected above {MIN_DET_CONF:.3f} in pool (best={best_c})"
            elif colors and not chosen_det.color_matched:
                rejected = True
                reason = f"detected '{chosen_det.label}' ({chosen_det.conf:.2f}) color mismatch: {chosen_det.color_detail}"
            elif chosen_det.conf < 0.22 and chosen_det.clip_crop_margin < MIN_CROP_CLIP_MARGIN:
                rejected = True
                reason = f"low-conf '{chosen_det.label}' ({chosen_det.conf:.2f}) failed crop CLIP check (margin={chosen_det.clip_crop_margin:+.3f})"
            elif chosen_co is not None and not chosen_co.required_ok:
                rejected = True
                reason = f"missing required co-object(s): {', '.join(chosen_co.missing)}"
            else:
                rejected = False
                c_txt = f", {chosen_det.color_detail}" if colors else ""
                t_txt = f", temp={pq.temporal_rel}" if pq.temporal_rel else ""
                m_txt = f", mot={pq.motion_cue}({chosen_motion:+.3f})" if pq.motion_cue else ""
                r_txt = ", ROI" if chosen_det.from_roi else ""
                reason = f"grounded '{chosen_det.label}' conf={chosen_det.conf:.2f} clip={chosen_det.clip_crop_margin:+.3f}{c_txt}{t_txt}{m_txt}{r_txt}"
        else:
            rejected = is_rejected(color_diff, cf_margin)
            reason = (
                f"CLIP fallback reject: cd={color_diff:+.3f}, cf={cf_margin:+.3f}"
                if rejected else f"CLIP fallback accept: cd={color_diff:+.3f}, cf={cf_margin:+.3f}"
            )

        debug_rows.append({
            "id": query["id"],
            "candidate_video_id": video_id,
            "candidate_time_s": time_s,
            "score": round(float(chosen_score), 4),
            "event_score": round(ev_score, 4),
            "temporal_rel": pq.temporal_rel,
            "motion_cue": pq.motion_cue,
            "target_noun": pq.primary_claim.noun if pq.primary_claim else None,
            "target_phrase": pq.primary_claim.target_phrase if pq.primary_claim else None,
            "target_colors": pq.primary_claim.colors if pq.primary_claim else [],
            "det_label": chosen_det.label if chosen_det else None,
            "det_conf": chosen_det.conf if chosen_det else None,
            "det_box": chosen_det.box if chosen_det else None,
            "det_from_roi": chosen_det.from_roi if chosen_det else False,
            "clip_crop_score": chosen_det.clip_crop_score if chosen_det else None,
            "clip_crop_margin": chosen_det.clip_crop_margin if chosen_det else None,
            "color_score": chosen_det.color_score if chosen_det else None,
            "color_matched": chosen_det.color_matched if chosen_det else None,
            "cooccur_ok": chosen_co.ok if chosen_co else None,
            "cooccur_missing": chosen_co.missing if chosen_co else [],
            "secondary_boxes": chosen_co.secondary_boxes if chosen_co else [],
            "rerank_terms": terms,
            "best_tile": best_tile_name,
            "score_pct": round(score_pct, 4),
            "score_z": round(score_z, 3),
            "color_diff": round(color_diff, 4),
            "cf_margin": round(cf_margin, 4),
            "decision": "NOT_FOUND" if rejected else "FOUND",
            "reason": reason,
        })
        if rejected:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
            print(f"{query['id']}: NOT_FOUND (candidate {video_id}@{time_s}s) — {reason}")
        else:
            answers.append({
                "id": query["id"],
                "status": "FOUND",
                "video_id": video_id,
                "time_s": time_s,
                "score": round(float(chosen_score), 4),
            })

    latency_ms = (time.time() - start) * 1000.0
    if verifier is not None:
        verifier.save_crop_cache()
    Path(args.out).write_text(json.dumps(answers, indent=2))
    Path(args.out).with_name("answers_debug.json").write_text(
        json.dumps(debug_rows, indent=2))
    print(json.dumps(answers, indent=2))
    print(f"Warm query latency: {latency_ms:.1f} ms for {len(queries)} queries "
          f"({latency_ms/max(len(queries),1):.1f} ms/query) on {device}, "
          f"model {meta['model_id']}, index frames {meta['frames_processed']}, "
          f"grounding={'on' if verifier is not None else 'off'}")


def frame_at(path: Path, time_s: float) -> Image.Image:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No frame at {time_s}s in {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def tile_box(view: str, frame_w: int, frame_h: int, thumb_w: int, thumb_h: int,
             cols: int = GRID_COLS, rows: int = GRID_ROWS, scale: float = TILE_SCALE):
    if not view.startswith("tile") or len(view) != 6:
        return None
    row, col = int(view[4]), int(view[5])
    if row >= rows or col >= cols:
        return None
    side = int(min(frame_w, frame_h) * scale)
    xs = [0] if cols == 1 else [int(round(i * (frame_w - side) / (cols - 1))) for i in range(cols)]
    ys = [0] if rows == 1 else [int(round(i * (frame_h - side) / (rows - 1))) for i in range(rows)]
    x, y = xs[col], ys[row]
    return (x / frame_w * thumb_w, y / frame_h * thumb_h,
            (x + side) / frame_w * thumb_w, (y + side) / frame_h * thumb_h)


def cmd_contact_sheet(args):
    dbg_path = Path(args.debug) if getattr(args, "debug", None) else Path(args.answers).with_name("answers_debug.json")
    if dbg_path.exists():
        meta_cols, meta_rows, meta_scale = GRID_COLS, GRID_ROWS, TILE_SCALE
        idx_p = Path(args.index) / "index.json" if getattr(args, "index", None) else Path("index/index.json")
        if idx_p.exists():
            im = json.loads(idx_p.read_text())
            meta_cols = int(im.get("grid_cols", GRID_COLS))
            meta_rows = int(im.get("grid_rows", GRID_ROWS))
            meta_scale = float(im.get("tile_scale", TILE_SCALE))
        render_grounded_sheet(
            answers_path=args.answers,
            debug_path=dbg_path,
            queries_path=args.queries,
            videos_dir=args.videos,
            out_path=args.out,
            grid_cols=meta_cols,
            grid_rows=meta_rows,
            tile_scale=meta_scale,
        )
        return
    raise SystemExit(f"Debug audit file not found: {dbg_path} (run search first)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_index)
    p = sub.add_parser("search")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--videos", default=None)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--det-imgsz", type=int, default=1280)
    p.add_argument("--no-grounding", action="store_true")
    p.set_defaults(fn=cmd_search)
    p = sub.add_parser("contact-sheet")
    p.add_argument("--videos", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--debug", default=None)
    p.add_argument("--index", default=None)
    p.add_argument("--candidates", default=None)
    p.add_argument("--out", default="contact_sheet.jpg")
    p.set_defaults(fn=cmd_contact_sheet)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
