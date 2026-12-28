#!/usr/bin/env python3
"""Semantic video retrieval baseline (AI2SEE Stage 1).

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
BATCH = 16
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
        emb = embed_images(model, processor, [f for _, f in frames], device)
        all_emb.append(emb)
        meta.extend({"video_id": video_id, "time_s": t} for t, _ in frames)
        print(f"{video_id}: {len(frames)} frames")
    embeddings = np.concatenate(all_emb, axis=0)
    np.savez_compressed(out_dir / "embeddings.npz", embeddings=embeddings)
    index_meta = {
        "model_id": MODEL_ID,
        "device": device,
        "sample_fps": SAMPLE_FPS,
        "frames_processed": len(meta),
        "embedding_dim": int(embeddings.shape[1]),
        "indexing_time_s": round(time.time() - start, 2),
        "frames": meta,
    }
    (out_dir / "index.json").write_text(json.dumps(index_meta, indent=2))
    size = sum(p.stat().st_size for p in out_dir.iterdir())
    print(f"Indexed {len(meta)} frames from {len(files)} videos "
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
        best = int(np.argmax(sims[qi]))
        frame = meta["frames"][best]
        answers.append({
            "id": query["id"],
            "status": "FOUND",
            "video_id": frame["video_id"],
            "time_s": frame["time_s"],
            "score": round(float(sims[qi][best]), 4),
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


def cmd_contact_sheet(args):
    """Best frame per query, labelled with query id, video and timestamp."""
    answers = json.loads(Path(args.answers).read_text())
    queries = {q["id"]: q["text"] for q in json.loads(Path(args.queries).read_text())}
    videos_dir = Path(args.videos)
    thumb_w, thumb_h, label_h = 480, 270, 64
    cols = 2
    rows = (len(answers) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, ans in enumerate(answers):
        path = next(videos_dir.glob(ans["video_id"] + ".*"))
        img = frame_at(path, ans["time_s"]).resize((thumb_w, thumb_h))
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + label_h)
        sheet.paste(img, (x, y))
        draw.text((x + 8, y + thumb_h + 6),
                  f"{ans['id']}  {ans['video_id']} @ {ans['time_s']}s  "
                  f"score={ans['score']}", fill="black")
        draw.text((x + 8, y + thumb_h + 28),
                  queries.get(ans["id"], "")[:72], fill="dimgray")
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
    p.set_defaults(fn=cmd_contact_sheet)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
