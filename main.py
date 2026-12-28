#!/usr/bin/env python3
"""Semantic video retrieval (AI2SEE Stage 3: rejection).

Index: sample each video at 1 fps, embed frames with CLIP
(openai/clip-vit-base-patch32 via Hugging Face transformers),
L2-normalise, and save embeddings + metadata to disk.
Search: embed each query text with the same CLIP text encoder and
return the frame with maximum cosine similarity across all videos.

Score = cosine similarity between CLIP text and image embeddings
(range roughly -1..1, typically 0.15-0.35 for a good match).
"""
import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
SAMPLE_FPS = 1.0
BATCH = 32
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def load_model(device):
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor


def normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@torch.no_grad()
def embed_images(model, processor, images, device):
    out = []
    for i in range(0, len(images), BATCH):
        batch = images[i:i + BATCH]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        out.append(feats.cpu().numpy().astype(np.float32))
    return normalise(np.concatenate(out, axis=0))


@torch.no_grad()
def embed_texts(model, processor, texts, device):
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


def tile_views(img):
    """Full frame + overlapping square tiles (3 cols x 2 rows).

    Small objects (drink dispensers, snack packets, a hydrant) occupy
    <1% of a 1920px surveillance frame and vanish when CLIP resizes the
    whole frame to 224px. Square tiles (side = 75% of frame height)
    each get their own 224px input with no aspect distortion, roughly
    2.4x effective zoom; overlap avoids cutting objects on boundaries.
    The full frame is kept undistorted for global-context queries.
    """
    w, h = img.size
    side = int(h * 0.75)
    xs = [0, (w - side) // 2, w - side]
    ys = [0, h - side]
    views = [("full", img)]
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            views.append((f"tile{r}{c}",
                          img.crop((x, y, x + side, y + side)).resize((224, 224))))
    return views


def aggregate_scores(sims_row, frames):
    """Combine per-view similarities into one score per (video, time).

    score = 0.5 * full-frame + 0.5 * best tile. Pure max over tiles
    inflates scores (more chances to match by luck) and regressed
    large-object queries in testing; blending keeps global context
    while letting a strong tile rescue a small object.
    Returns {(video_id, time_s): score}.
    """
    full, best_tile = {}, {}
    for sim, fr in zip(sims_row, frames):
        key = (fr["video_id"], fr["time_s"])
        if fr.get("view", "full") == "full":
            full[key] = float(sim)
        else:
            best_tile[key] = max(best_tile.get(key, -1.0), float(sim))
    return {k: 0.5 * full.get(k, best_tile.get(k, 0.0))
            + 0.5 * best_tile.get(k, full.get(k, 0.0))
            for k in set(full) | set(best_tile)}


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
                view_meta.append({"video_id": video_id, "time_s": t,
                                  "view": view_name})
        emb = embed_images(model, processor, views, device)
        all_emb.append(emb)
        meta.extend(view_meta)
        print(f"{video_id}: {len(frames)} frames x {len(views)//max(len(frames),1)} views")
    embeddings = np.concatenate(all_emb, axis=0)
    np.savez_compressed(out_dir / "embeddings.npz", embeddings=embeddings)
    index_meta = {
        "model_id": MODEL_ID,
        "device": device,
        "sample_fps": SAMPLE_FPS,
        "frames_processed": len({(m["video_id"], m["time_s"]) for m in meta}),
        "views_processed": len(meta),
        "views_per_frame": 7,
        "embedding_dim": int(embeddings.shape[1]),
        "indexing_time_s": round(time.time() - start, 2),
        "frames": meta,
    }
    (out_dir / "index.json").write_text(json.dumps(index_meta, indent=2))
    size = sum(p.stat().st_size for p in out_dir.iterdir())
    print(f"Indexed {len(meta)} views from {len(files)} videos "
          f"in {index_meta['indexing_time_s']}s on {device}; "
          f"index size {size/1024:.1f} KiB -> {out_dir}")


def parse_temporal(text: str):
    """Split a query into (event_clause, relation, cond_clause).

    Handles both leading ('After <cond>, show <event>') and trailing
    ('<event> after/before/when <cond>') temporal clauses.
    """
    t = text.strip().rstrip(".")
    m = re.match(r"^(after|before)\s+(.+?),\s*(?:find|show)\s+(.+)$", t, flags=re.I)
    if m:
        return m.group(3).strip(), m.group(1).lower(), m.group(2).strip()
    m = re.match(r"^(?:find|show)\s+(.+?)(?:,?\s+\b(after|before|when)\b\s+(.+))$",
                 t, flags=re.I)
    if m:
        rel = m.group(2).lower()
        return m.group(1).strip(), (None if rel == "when" else rel), m.group(3).strip()
    return re.sub(r"^(find|show)\s+", "", t, flags=re.I), None, None


def clean_cond(cond: str):
    """Strip temporal state verbs from condition clause; return (text, is_gone)."""
    gone = bool(re.search(r"\b(gone|left|absent)\b", cond, flags=re.I))
    c = re.sub(r"\b(is|are|has|have|was|were)\s+(gone|arrived(\s+there)?|left)\b",
               "", cond, flags=re.I)
    c = re.sub(r"\b(appears|arrives|leaves)\b", "", c, flags=re.I)
    return re.sub(r"\s+", " ", c).strip(" ,."), gone


def clean_query(text: str) -> str:
    """Return the main event clause for single-frame CLIP embedding."""
    return parse_temporal(text)[0]


COLORS = ["red","pink","orange","yellow","green","blue","black","white",
          "silver","brown","purple"]
ADJECTIVES = COLORS + ["light-colored","bright","camouflage-pattern",
                       "wooden","pale","slim","small","large",
                       "freestanding","dark","light"]
OBJECT_WORDS = ["cyclist","bicycle","bus","sign","handbag","helmet",
                "sunglasses","backpack","hydrant","dispensers","packets",
                "bench","benches","table","chair","chairs","person",
                "pedestrian","top","shirt","jacket","shoes","bag",
                "drinks","area"]
# Rejection thresholds calibrated on Q01-Q13 (genuine) + 25 synthetic
# absent queries made by swapping a colour/object in Q01-Q13.
# Grid search maximising balanced accuracy chose these values
# (calibration: 11/13 genuine kept, 9/25 synthetic absent rejected).
REJECT_COLOR_DIFF = -0.004
REJECT_CF_MARGIN = 0.002


def counterfactuals(text, limit: int = 4):
    """Up to `limit` diverse colour/object-swap probes (Stage 4 speedup)."""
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


def rejection_features(text, base_scores, key, score_fn):
    """(color_diff, cf_margin) for the chosen frame.

    color_diff: chosen-frame query score minus best score of the
    adjective-stripped query. If removing colours/adjectives makes
    retrieval *better*, the stated attributes probably are not in
    the footage (e.g. "yellow bus" when the bus is white).
    cf_margin: query score at the chosen frame minus the best
    colour/object-swap counterfactual score at the same frame.
    CLIP margins are near zero even for genuine matches, so this is
    only a weak gate; the colour/adjective term does the work.
    """
    base = base_scores[key]
    stripped = re.sub(r"\b(" + "|".join(ADJECTIVES) + r")\b", "",
                      text.lower(), flags=re.I)
    color_diff = base - max(score_fn([stripped])[0].values())
    cfs = counterfactuals(text)
    cf_max = max((s[key] for s in score_fn(cfs)), default=base)
    return color_diff, base - cf_max


def is_rejected(color_diff, cf_margin):
    return color_diff < REJECT_COLOR_DIFF and cf_margin < REJECT_CF_MARGIN


def aggregate_scores_batch(sims_mat, frames):
    """Vectorized version of aggregate_scores for (Q, N_views) -> (keys, (Q, N_frames))."""
    keys = sorted({(fr["video_id"], fr["time_s"]) for fr in frames})
    key_to_i = {k: i for i, k in enumerate(keys)}
    full_idx = np.zeros(len(keys), dtype=np.int32)
    tile_groups = [[] for _ in range(len(keys))]
    for fi, fr in enumerate(frames):
        ki = key_to_i[(fr["video_id"], fr["time_s"])]
        if fr.get("view", "full") == "full":
            full_idx[ki] = fi
        else:
            tile_groups[ki].append(fi)
    tile_mat = np.array(tile_groups, dtype=np.int32)
    full_s = sims_mat[:, full_idx]
    tile_s = sims_mat[:, tile_mat].max(axis=2) if tile_mat.size else full_s
    return keys, 0.5 * full_s + 0.5 * tile_s, full_idx, tile_mat


def apply_temporal(ev_row, cond_row, rel, gone, vid_ranges,
                   window: int = 20, weight: float = 0.25):
    """Boost frames whose neighbouring 1fps window matches before/after order."""
    out = ev_row.copy()
    for lo, hi in vid_ranges.values():
        c_slice = cond_row[lo:hi]
        c_mean = float(np.mean(c_slice))
        n = hi - lo
        for i in range(n):
            if rel == "after":
                prior = float(np.max(c_slice[max(0, i - window):i])) if i > 0 else 0.0
                bonus = max(0.0, prior - c_slice[i]) if gone else max(0.0, prior - c_mean)
            else:
                fut = float(np.max(c_slice[i + 1:min(n, i + 1 + window)])) if i + 1 < n else 0.0
                bonus = max(0.0, fut - c_slice[i])
            out[lo + i] += weight * bonus
    return out


def cmd_search(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index_dir = Path(args.index)
    meta = json.loads((index_dir / "index.json").read_text())
    embeddings = np.load(index_dir / "embeddings.npz")["embeddings"]
    queries = json.loads(Path(args.queries).read_text())
    model, processor = load_model(device)
    # Warm-up so reported latency excludes first-call overhead.
    embed_texts(model, processor, ["warm up"], device)
    start = time.time()

    # Parse temporal clauses and batch/deduplicate all probes.
    parsed = [parse_temporal(q["text"]) for q in queries]
    q_cleans = [ev for ev, _, _ in parsed]
    cond_info = [clean_cond(c) if c else (None, False) for _, _, c in parsed]
    cond_texts = [ct for ct, _ in cond_info if ct]
    stripped_list = [
        clean_query(re.sub(r"\b(" + "|".join(ADJECTIVES) + r")\b", "",
                           q["text"].lower(), flags=re.I))
        for q in queries
    ]
    cf_lists = [[clean_query(c) for c in counterfactuals(q["text"])] for q in queries]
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
    keys, qs_mat, full_idx, tile_mat = aggregate_scores_batch(
        t_emb[q_idx] @ embeddings.T, frames)
    _, ss_mat, _, _ = aggregate_scores_batch(
        t_emb[s_idx] @ embeddings.T, frames)

    vid_ranges = {}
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

    answers, debug_rows = [], []
    for qi, query in enumerate(queries):
        ev_row = qs_mat[qi]
        _, rel, _ = parsed[qi]
        ct, gone = cond_info[qi]
        if rel and ct and cond_mat is not None:
            tot_row = apply_temporal(ev_row, cond_mat[ct], rel, gone, vid_ranges)
        else:
            tot_row = ev_row
        best_ki = int(np.argmax(tot_row))
        video_id, time_s = keys[best_ki]
        ev_score = float(ev_row[best_ki])
        score = float(tot_row[best_ki])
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

        row_vals = tot_row
        score_pct = float(np.mean(row_vals <= score))
        score_z = float((score - row_vals.mean()) / max(row_vals.std(), 1e-6))
        rejected = is_rejected(color_diff, cf_margin)

        debug_rows.append({
            "id": query["id"],
            "candidate_video_id": video_id,
            "candidate_time_s": time_s,
            "score": round(score, 4),
            "event_score": round(ev_score, 4),
            "temporal_rel": rel,
            "score_pct": round(score_pct, 4),
            "score_z": round(score_z, 3),
            "color_diff": round(color_diff, 4),
            "cf_margin": round(cf_margin, 4),
            "decision": "NOT_FOUND" if rejected else "FOUND",
        })
        if rejected:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
            print(f"{query['id']}: NOT_FOUND (candidate {video_id}@{time_s}s "
                  f"score={score:.3f} color_diff={color_diff:+.3f} "
                  f"cf_margin={cf_margin:+.3f})")
        else:
            answers.append({
                "id": query["id"],
                "status": "FOUND",
                "video_id": video_id,
                "time_s": time_s,
                "score": round(score, 4),
            })
    latency_ms = (time.time() - start) * 1000.0
    Path(args.out).write_text(json.dumps(answers, indent=2))
    Path(args.out).with_name("answers_debug.json").write_text(
        json.dumps(debug_rows, indent=2))
    print(json.dumps(answers, indent=2))
    print(f"Warm query latency: {latency_ms:.1f} ms for {len(queries)} queries "
          f"({latency_ms/len(queries):.1f} ms/query) on {device}, "
          f"model {meta['model_id']}, index frames {meta['frames_processed']}")


def frame_at(path: Path, time_s: float):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No frame at {time_s}s in {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def tile_box(view, frame_w, frame_h, thumb_w, thumb_h):
    """Map a tile view name (tile<row><col>) to a box on the thumbnail.

    Tiles are squares of side 75% of frame height at 3 x-positions and
    2 y-positions (see tile_views). Returns (x0, y0, x1, y1) in
    thumbnail pixels, or None for the full-frame view.
    """
    if not view.startswith("tile") or len(view) != 6:
        return None
    row, col = int(view[4]), int(view[5])
    side = int(frame_h * 0.75)
    xs = [0, (frame_w - side) // 2, frame_w - side]
    ys = [0, frame_h - side]
    x, y = xs[col], ys[row]
    return (x / frame_w * thumb_w, y / frame_h * thumb_h,
            (x + side) / frame_w * thumb_w, (y + side) / frame_h * thumb_h)


def best_tiles(index_dir, queries):
    """Best-matching tile view per query at each (video, time).

    Re-embeds the query texts and scores them against the saved index,
    so the box drawn on the contact sheet is the tile that actually
    drove the retrieval score -- a localisation hint from the tiling
    pipeline, not an object-detector bounding box.
    Returns {query_id: {(video_id, time_s): (view, tile_score)}}.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((Path(index_dir) / "index.json").read_text())
    embeddings = np.load(Path(index_dir) / "embeddings.npz")["embeddings"]
    model, processor = load_model(device)
    q_emb = embed_texts(model, processor,
                        [clean_query(q["text"]) for q in queries], device)
    sims = q_emb @ embeddings.T
    out = {}
    for qi, query in enumerate(queries):
        per_frame = {}
        for sim, fr in zip(sims[qi], meta["frames"]):
            if fr.get("view", "full") == "full":
                continue
            key = (fr["video_id"], fr["time_s"])
            if key not in per_frame or sim > per_frame[key][1]:
                per_frame[key] = (fr["view"], float(sim))
        out[query["id"]] = per_frame
    return out


def cmd_contact_sheet(args):
    """Best frame per query, labelled FOUND (green) / NOT_FOUND (red).

    For NOT_FOUND answers the rejected candidate frame is shown with
    a red border when --candidates (baseline answers) is supplied.
    With --index, a square is drawn around the best-matching tile
    region for each query (the tile whose embedding scored highest
    at that frame), labelled with the tile name.
    """
    answers = json.loads(Path(args.answers).read_text())
    candidates = {}
    if getattr(args, "candidates", None):
        candidates = {a["id"]: a for a in
                      json.loads(Path(args.candidates).read_text())}
    query_list = json.loads(Path(args.queries).read_text())
    queries = {q["id"]: q["text"] for q in query_list}
    tiles = best_tiles(args.index, query_list) if getattr(args, "index", None) else {}
    videos_dir = Path(args.videos)
    thumb_w, thumb_h, label_h = 480, 270, 72
    cols = 2
    rows = (len(answers) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, ans in enumerate(answers):
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + label_h)
        found = ans.get("status") == "FOUND"
        cand = ans if found else candidates.get(ans["id"], ans)
        vid = cand.get("video_id") or cand.get("candidate_video_id")
        ts = cand.get("time_s") if "time_s" in cand else cand.get("candidate_time_s")
        if vid is not None and ts is not None:
            path = next(videos_dir.glob(vid + ".*"))
            frame = frame_at(path, ts)
            img = frame.resize((thumb_w, thumb_h))
            sheet.paste(img, (x, y))
            detail = f"{vid} @ {ts}s score={cand.get('score')}"
            # Square around the best-matching tile region for this query.
            hit = tiles.get(ans["id"], {}).get((vid, ts))
            if hit:
                view, tile_score = hit
                box = tile_box(view, frame.width, frame.height, thumb_w, thumb_h)
                if box:
                    bx0, by0, bx1, by1 = (x + box[0], y + box[1],
                                          x + box[2], y + box[3])
                    box_color = (255, 200, 0) if found else (255, 80, 0)
                    for wdt in range(4):
                        draw.rectangle([bx0 + wdt, by0 + wdt, bx1 - wdt, by1 - wdt],
                                       outline=box_color)
                    tag = f"best tile {view} {tile_score:.3f}"
                    draw.rectangle([bx0, by0 + 4, bx0 + 8 + 7 * len(tag), by0 + 22],
                                   fill=box_color)
                    draw.text((bx0 + 4, by0 + 7), tag, fill="black")
                    detail += f"  [{view}]"
        else:
            detail = "no candidate frame"
        color = (0, 128, 0) if found else (200, 0, 0)
        for wdt in range(6):
            draw.rectangle([x + wdt, y + wdt, x + thumb_w - 1 - wdt,
                            y + thumb_h - 1 - wdt], outline=color)
        draw.rectangle([x, y + thumb_h, x + thumb_w, y + thumb_h + label_h],
                       fill=(230, 245, 230) if found else (250, 230, 230))
        draw.text((x + 8, y + thumb_h + 6),
                  f"{ans['id']}  {ans['status']}  {detail}", fill=color)
        draw.text((x + 8, y + thumb_h + 28),
                  queries.get(ans["id"], "")[:72], fill="black")
        draw.text((x + 8, y + thumb_h + 48),
                  ("FOUND - square = best-matching tile region" if found else
                   "NOT_FOUND - rejected candidate, square = best tile"),
                  fill=color)
    sheet.save(args.out)
    print(f"Wrote {args.out}")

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
    p.set_defaults(fn=cmd_search)
    p = sub.add_parser("contact-sheet")
    p.add_argument("--videos", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", default="contact_sheet.jpg")
    p.add_argument("--candidates", default=None,
                   help="baseline answers JSON for NOT_FOUND frames")
    p.add_argument("--index", default=None,
                   help="index dir; draw best-tile square per query")
    p.set_defaults(fn=cmd_contact_sheet)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
