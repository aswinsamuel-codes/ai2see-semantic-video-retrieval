"""Reproducible Stage 4 benchmark: cold (unseen) vs warm (repeated) search.

Writes benchmark.json with:
  - device / CPU / total RAM / peak RSS MB
  - index metrics (frames, views, build time, on-disk size)
  - cold_start_total_ms (model + index + detector load + 1 full cold pass)
  - cold_unseen_per_query (median, p95, full_list_ms with empty caches)
  - warm_repeated_per_query (3 passes after 1 warm-up; median, p95, full_list_ms)
  - explicit caching disclosure
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from main import (
    MAX_POOL,
    SCENE_GATE_MARGIN,
    TOP_K,
    _compute_motion_score,
    _read_bgr_frame,
    _resolve_videos_dir,
    aggregate_scores_batch,
    apply_temporal,
    clean_query,
    counterfactuals,
    embed_texts,
    load_model,
    select_diverse_candidates,
)
from retrieval.query_parser import parse_query
from retrieval.verifier import OpenVocabVerifier

PROC = psutil.Process(os.getpid())


def rss_mb() -> float:
    return PROC.memory_info().rss / (1024 * 1024)


def run_pass(
    queries,
    model,
    processor,
    verifier: OpenVocabVerifier,
    embeddings: np.ndarray,
    frames: list[dict],
    video_files: dict[str, Path],
    device: str,
    clear_caches: bool,
    frame_cache: dict,
    probe_cache: dict,
) -> tuple[list[float], float]:
    """Run all queries sequentially, timing each query end-to-end."""
    if clear_caches:
        frame_cache.clear()
        probe_cache.clear()
        verifier.clear_cache()

    t_pass0 = time.time()
    per_q_ms: list[float] = []
    parsed = [parse_query(q["text"]) for q in queries]
    vocab: list[str] = []
    for pq in parsed:
        vocab.extend(verifier.expand_classes(pq.primary_claim))
        if pq.support_claim is not None:
            vocab.extend(verifier.expand_classes(pq.support_claim))
        for con in pq.cooccur_claims[:2]:
            vocab.extend(verifier.expand_classes(con.claim))
    vocab = list(dict.fromkeys(vocab))
    verifier.set_vocabulary(vocab)
    vocab_key = tuple(dict.fromkeys(c.strip().lower() for c in vocab if c and c.strip()))

    for q, pq in zip(queries, parsed):
        t0 = time.time()
        ev = pq.event_clause
        cond = pq.cond_text
        stripped = pq.stripped_event or ev
        cfs = [clean_query(c) for c in counterfactuals(ev)]
        texts = list(dict.fromkeys([ev] + ([cond] if cond else []) + [stripped] + cfs))
        missing = [t for t in texts if t not in probe_cache]
        if missing:
            embs = embed_texts(model, processor, missing, device)
            for t_str, vec in zip(missing, embs):
                probe_cache[t_str] = vec
        t_emb = np.stack([probe_cache[t] for t in texts], axis=0)
        t_map = {t: i for i, t in enumerate(texts)}

        keys, qs, full_idx, tile_mat = aggregate_scores_batch(t_emb[[t_map[ev]]] @ embeddings.T, frames)
        _, ss, _, _ = aggregate_scores_batch(t_emb[[t_map[stripped]]] @ embeddings.T, frames)
        vid_ranges: dict[str, list[int]] = {}
        for i, (v, _) in enumerate(keys):
            if v not in vid_ranges:
                vid_ranges[v] = [i, i + 1]
            else:
                vid_ranges[v][1] = i + 1
        ev_row = qs[0]
        if pq.temporal_rel and cond:
            _, cs, _, _ = aggregate_scores_batch(t_emb[[t_map[cond]]] @ embeddings.T, frames)
            tot_row = apply_temporal(ev_row, cs[0], pq.temporal_rel, pq.cond_is_gone, vid_ranges)
        else:
            tot_row = ev_row

        cand_indices = select_diverse_candidates(tot_row, keys, top_k=TOP_K, max_pool=MAX_POOL)
        max_base_s = float(np.max(tot_row))
        if pq.primary_claim is not None:
            found_any = False
            for ki in cand_indices:
                vid_k, ts_k = keys[ki]
                vpath = video_files.get(vid_k)
                if vpath is None:
                    continue
                if (vid_k, ts_k) not in frame_cache:
                    bgr = _read_bgr_frame(vpath, ts_k)
                    if bgr is not None:
                        frame_cache[(vid_k, ts_k)] = bgr
                bgr = frame_cache.get((vid_k, ts_k))
                if bgr is None:
                    continue
                ck_str = f"{vid_k}@{ts_k}"
                det = verifier.verify_claim_on_frame(
                    bgr, pq.primary_claim, support_claim=pq.support_claim,
                    cache_key=ck_str, allow_roi=False, cooccur_claims=pq.cooccur_claims,
                )
                if det is not None:
                    co = verifier.check_cooccurrence(bgr, det.box, pq.cooccur_claims, cache_key=ck_str)
                    v_lo, v_hi = vid_ranges[vid_k]
                    _compute_motion_score(vpath, ts_k, det.box, pq.motion_cue, ev_row, ki, v_lo, v_hi, frame_cache, vid_k)
                    scene_ok = float(tot_row[ki]) >= max_base_s - SCENE_GATE_MARGIN
                    if scene_ok and det.conf >= 0.015 and det.color_matched and co.required_ok:
                        found_any = True
            if not found_any:
                full_dets = {ck[0]: dets for ck, dets in verifier._frame_cache.items() if ck[1] == vocab_key}
                tcls = verifier.expand_classes(pq.primary_claim)
                if tcls:
                    verifier.set_vocabulary(tcls)
                for ki in cand_indices[:4]:
                    vid_k, ts_k = keys[ki]
                    bgr = frame_cache.get((vid_k, ts_k))
                    if bgr is not None:
                        ck_str = f"{vid_k}@{ts_k}"
                        verifier.verify_claim_on_frame(
                            bgr, pq.primary_claim, support_claim=pq.support_claim,
                            cache_key=ck_str, focused=True,
                            allow_roi=(pq.support_claim is not None),
                            support_dets=full_dets.get(ck_str),
                            cooccur_claims=pq.cooccur_claims,
                        )
                verifier.set_vocabulary(vocab)
        per_q_ms.append((time.time() - t0) * 1000.0)

    return per_q_ms, (time.time() - t_pass0) * 1000.0


def main():
    index_dir = Path("index")
    queries = json.loads(Path("queries.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t_cold0 = time.time()
    meta = json.loads((index_dir / "index.json").read_text())
    embeddings = np.load(index_dir / "embeddings.npz")["embeddings"].astype(np.float32)
    model, processor = load_model(device)
    verifier = OpenVocabVerifier(
        imgsz=1280,
        clip_model=model,
        clip_processor=processor,
        device=device,
        cache_dir=index_dir,
        model_id=meta["model_id"],
        load_disk_cache=False,
    )
    videos_dir = _resolve_videos_dir(type("A", (), {"videos": None})(), meta)
    video_files = {p.stem: p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"} if videos_dir else {}
    load_ms = (time.time() - t_cold0) * 1000.0
    peak_mb = rss_mb()

    frame_cache, probe_cache = {}, {}
    cold_pq, cold_list_ms = run_pass(
        queries, model, processor, verifier, embeddings, meta["frames"], video_files,
        device, clear_caches=True, frame_cache=frame_cache, probe_cache=probe_cache,
    )
    cold_total_ms = load_ms + cold_list_ms
    peak_mb = max(peak_mb, rss_mb())

    # Warm-up pass (populates probe/frame/detector/vocab/crop caches).
    _ = run_pass(
        queries, model, processor, verifier, embeddings, meta["frames"], video_files,
        device, clear_caches=False, frame_cache=frame_cache, probe_cache=probe_cache,
    )
    verifier.save_crop_cache()
    peak_mb = max(peak_mb, rss_mb())

    warm_pq, warm_totals = [], []
    for _ in range(3):
        pq, tot = run_pass(
            queries, model, processor, verifier, embeddings, meta["frames"], video_files,
            device, clear_caches=False, frame_cache=frame_cache, probe_cache=probe_cache,
        )
        warm_pq.extend(pq)
        warm_totals.append(tot)
        peak_mb = max(peak_mb, rss_mb())

    idx_bytes = sum(
        p.stat().st_size for p in index_dir.iterdir()
        if p.name in ("embeddings.npz", "index.json")
    )
    crop_cache_path = index_dir / "crop_cache.npz"
    crop_cache_kib = round(crop_cache_path.stat().st_size / 1024.0, 1) if crop_cache_path.exists() else 0.0
    report = {
        "device": device,
        "cpu": platform.processor(),
        "logical_cores": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "peak_ram_mb": round(peak_mb, 1),
        "model_id": meta["model_id"],
        "detector": "yolov8s-worldv2 (imgsz=1280)",
        "frames_processed": meta["frames_processed"],
        "views_processed": meta["views_processed"],
        "views_per_frame": meta["views_per_frame"],
        "embedding_dtype": meta.get("embedding_dtype", "float32"),
        "indexing_time_s": meta["indexing_time_s"],
        "index_size_kib": round(idx_bytes / 1024.0, 1),
        "crop_cache_kib": crop_cache_kib,
        "num_queries": len(queries),
        "cold_load_ms": round(load_ms, 1),
        "cold_start_total_ms": round(cold_total_ms, 1),
        "cold_unseen": {
            "median_ms_per_query": round(float(np.median(cold_pq)), 1),
            "p95_ms_per_query": round(float(np.percentile(cold_pq, 95)), 1),
            "full_list_ms": round(cold_list_ms, 1),
            "caching": "none (empty probe, frame, detector, YOLO-World vocab text-feature, and CLIP crop-embedding caches)",
        },
        "warm_repeated_3_passes": {
            "runs": len(warm_pq),
            "median_ms_per_query": round(float(np.median(warm_pq)), 1),
            "p95_ms_per_query": round(float(np.percentile(warm_pq, 95)), 1),
            "full_list_avg_ms": round(float(np.mean(warm_totals)), 1),
            "caching": "component-level only (no query->answer cache): models loaded once; probe text embeddings, YOLO-World vocabulary text features (in-memory), decoded BGR frames, per-frame YOLO-World detections, and normalized float32 CLIP crop embeddings (in-memory + index/crop_cache.npz, kept float32 for bit-exact parity) cached across repeated passes",
        },
    }
    Path("benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
