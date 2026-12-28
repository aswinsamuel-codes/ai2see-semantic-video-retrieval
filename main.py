#!/usr/bin/env python3
"""Semantic video retrieval (AI2SEE Stage 2: crop tiling).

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
MIN_SCORE = 0.235
MIN_MARGIN = 0.011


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
        feats = model.get_image_features(**inputs).pooler_output
        out.append(feats.cpu().numpy().astype(np.float32))
    return normalise(np.concatenate(out, axis=0))


@torch.no_grad()
def embed_texts(model, processor, texts, device):
    inputs = processor(text=texts, return_tensors="pt", padding=True,
                       truncation=True).to(device)
    feats = model.get_text_features(**inputs).pooler_output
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


def clean_query(text: str) -> str:
    """Strip imperative prefix and trailing temporal clause.

    CLIP is a single-frame model: it cannot represent "after X is gone"
    and instead matches the nouns in that clause (e.g. it returned the
    bus itself for "...after the bus ... are gone"). Searching the main
    clause only fixed that failure in Stage 1 verification.
    """
    text = re.sub(r"^(find|show)\s+", "", text.strip(), flags=re.I)
    text = re.split(r"\s+(?:after|before|when)\s+", text, flags=re.I)[0]
    return text.rstrip(".")


def decide_match(scores, min_score: float = MIN_SCORE,
                 min_margin: float = MIN_MARGIN):
    """Return (video_id, time_s, score) or None if rejected as NOT_FOUND.

    Rejects when the top score is below `min_score` or when its margin
    over the best-scoring frame from any other video is below `min_margin`.
    """
    if not scores:
        return None
    (best_vid, best_t), best_s = max(scores.items(), key=lambda kv: kv[1])
    other = [s for (vid, _), s in scores.items() if vid != best_vid]
    margin = best_s - (max(other) if other else 0.0)
    if best_s < min_score or margin < min_margin:
        return None
    return best_vid, best_t, float(best_s)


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
    q_emb = embed_texts(model, processor, [clean_query(q["text"]) for q in queries], device)
    sims = q_emb @ embeddings.T
    answers = []
    for qi, query in enumerate(queries):
        scores = aggregate_scores(sims[qi], meta["frames"])
        match = decide_match(scores)
        if match is None:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
        else:
            video_id, time_s, score = match
            answers.append({
                "id": query["id"],
                "status": "FOUND",
                "video_id": video_id,
                "time_s": time_s,
                "score": round(score, 4),
            })
    latency_ms = (time.time() - start) * 1000.0
    Path(args.out).write_text(json.dumps(answers, indent=2))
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


def tile_box(w: int, h: int, view_name: str):
    """Return (x0, y0, x1, y1) in source pixels for `tileRC`, or None."""
    if not view_name.startswith("tile") or len(view_name) != 6:
        return None
    r, c = int(view_name[4]), int(view_name[5])
    side = int(h * 0.75)
    xs = [0, (w - side) // 2, w - side]
    ys = [0, h - side]
    return xs[c], ys[r], xs[c] + side, ys[r] + side


def cmd_contact_sheet(args):
    """Best frame per query (Q01-Q20), green FOUND / red NOT_FOUND + yellow best tile."""
    answers = json.loads(Path(args.answers).read_text())
    q_list = json.loads(Path(args.queries).read_text())
    queries = {q["id"]: q["text"] for q in q_list}
    videos_dir = Path(args.videos)

    # Compute per-query top candidate & best tile from index when available.
    top_cand, best_tiles = {}, {}
    index_dir = Path(args.index)
    if (index_dir / "index.json").exists() and (index_dir / "embeddings.npz").exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        meta = json.loads((index_dir / "index.json").read_text())
        embeddings = np.load(index_dir / "embeddings.npz")["embeddings"]
        model, processor = load_model(device)
        q_emb = embed_texts(model, processor, [clean_query(q["text"]) for q in q_list], device)
        sims = q_emb @ embeddings.T
        for qi, q in enumerate(q_list):
            scores = aggregate_scores(sims[qi], meta["frames"])
            (bv, bt), bs = max(scores.items(), key=lambda kv: kv[1])
            top_cand[q["id"]] = (bv, bt, round(float(bs), 4))
            best_tiles[q["id"]] = (qi, sims[qi], meta["frames"])

    thumb_w, thumb_h, label_h = 480, 270, 64
    cols = 2
    rows = (len(answers) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, ans in enumerate(answers):
        qid = ans["id"]
        status = ans.get("status", "FOUND")
        is_found = status == "FOUND"
        color = "green" if is_found else "red"
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + label_h)

        if is_found:
            vid, ts, sc = ans["video_id"], ans["time_s"], ans["score"]
        elif qid in top_cand:
            vid, ts, sc = top_cand[qid]
        else:
            vid, ts, sc = None, None, None

        if vid is not None:
            path = next(videos_dir.glob(vid + ".*"))
            orig = frame_at(path, ts)
            ow, oh = orig.size
            img = orig.resize((thumb_w, thumb_h))
            sheet.paste(img, (x, y))
            if qid in best_tiles:
                _, sim_row, frames = best_tiles[qid]
                tile_sims = [
                    (float(sim_row[fi]), fr.get("view", ""))
                    for fi, fr in enumerate(frames)
                    if (fr["video_id"], fr["time_s"]) == (vid, ts)
                    and fr.get("view", "").startswith("tile")
                ]
                if tile_sims:
                    _, best_view = max(tile_sims, key=lambda kv: kv[0])
                    box = tile_box(ow, oh, best_view)
                    if box is not None:
                        sx, sy = thumb_w / ow, thumb_h / oh
                        bx0, by0, bx1, by1 = (
                            x + int(box[0] * sx),
                            y + int(box[1] * sy),
                            x + int(box[2] * sx),
                            y + int(box[3] * sy),
                        )
                        draw.rectangle([bx0, by0, bx1, by1], outline="yellow", width=4)
            header = f"{qid} [{status}]  {vid} @ {ts}s  score={sc}"
        else:
            draw.rectangle([x, y, x + thumb_w, y + thumb_h], fill="lightgray")
            header = f"{qid} [{status}]"

        draw.rectangle([x, y, x + thumb_w - 1, y + thumb_h - 1], outline=color, width=3)
        draw.text((x + 8, y + thumb_h + 6), header, fill=color)
        draw.text((x + 8, y + thumb_h + 28), queries.get(qid, "")[:72], fill="dimgray")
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
    p.add_argument("--index", default="index")
    p.add_argument("--out", default="contact_sheet.jpg")
    p.set_defaults(fn=cmd_contact_sheet)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
