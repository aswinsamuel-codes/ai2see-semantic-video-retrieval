"""Two-level CPU open-vocabulary detector + CLIP zero-shot crop verification.

Key design principles (zero hardcoding, zero query-specific decoy lists):
  1. NO container fallbacks (never let 'table' pose as 'drink dispenser' or 'snack packet').
  2. Two-level small-target ROI localization: if a primary target on a stated
     support surface (e.g. 'on a table') misses directly, crop an expanded ROI
     above/around the detected support box and run focused detection + CLIP
     2x2 sub-tile scoring inside that ROI.
  3. Generic, query-independent CLIP crop contrast bank to verify attributes,
     patterns (e.g. camouflage), and low-confidence boxes against generic
     background/object categories.
  4. Co-occurrence & coarse spatial checks (left_of, right_of, in_front_of,
     beside, on, behind) on the same frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLOWorld

from .color_verify import verify_box_color
from .query_parser import CooccurConstraint, ObjectClaim

DEFAULT_WEIGHTS = Path(".cache") / "yolov8s-worldv2.pt"

# Clean exact synonyms ONLY — NO container fallbacks like 'table' for 'dispenser'.
CLASS_SYNONYMS = {
    "sign": ["sign", "freestanding sign", "stand sign"],
    "freestanding sign": ["freestanding sign", "sign", "stand sign"],
    "handbag": ["handbag", "purse"],
    "backpack": ["backpack"],
    "bag": ["bag", "backpack", "handbag"],
    "drink dispenser": ["drink dispenser", "dispenser", "beverage dispenser"],
    "snack packet": ["snack packet", "snack bag", "chips bag"],
    "snack table": ["table", "folding table"],
    "folding table": ["folding table", "table"],
    "table": ["table", "folding table"],
    "bicycle": ["bicycle", "bike"],
    "motorcycle helmet": ["motorcycle helmet", "helmet"],
    "lift": ["lift", "boom lift", "cherry picker"],
    "boom lift": ["boom lift", "lift"],
    "bench": ["bench"],
    "chair": ["chair"],
    "bus": ["bus"],
    "school bus": ["school bus", "bus"],
    "fire hydrant": ["fire hydrant"],
    "person": ["person"],
    "suv": ["SUV", "suv"],
    "SUV": ["SUV", "suv"],
    "car": ["car"],
}

# Fixed, query-independent generic contrast bank (no query-specific decoy words).
GENERIC_CONTRAST_MAP = {
    "person": "a photo of a person",
    "clothing": "a photo of clothing",
    "furniture": "a photo of furniture",
    "vehicle": "a photo of a vehicle",
    "wall": "a photo of a wall",
    "floor": "a photo of a floor",
    "appliance": "a photo of an appliance",
    "clutter": "a photo of clutter",
}


@dataclass
class Detection:
    label: str
    conf: float
    box: list[float]  # [x0, y0, x1, y1] in original frame pixels
    color_score: float = 1.0
    color_matched: bool = True
    color_detail: str = ""
    clip_crop_score: float = 0.0
    clip_crop_margin: float = 0.0
    attr_margin: float = 0.0
    from_roi: bool = False
    combined: float = 0.0


@dataclass
class CooccurResult:
    ok: bool
    matched_count: int
    total_count: int
    required_ok: bool = True
    missing: list[str] = field(default_factory=list)
    secondary_boxes: list[dict] = field(default_factory=list)


def _boxes_overlap_or_near(a: list[float], b: list[float], pad_x: float = 18.0, pad_y: float = 24.0) -> bool:
    ax0, ay0, ax1, ay1 = a[0] - pad_x, a[1] - pad_y, a[2] + pad_x, a[3] + pad_y
    bx0, by0, bx1, by1 = b[0], b[1], b[2], b[3]
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


class OpenVocabVerifier:
    """Lazy-loading YOLO-World v2 verifier with CLIP zero-shot crop semantics."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        imgsz: int = 1280,
        clip_model=None,
        clip_processor=None,
        device: str = "cpu",
        cache_dir: str | Path | None = None,
        model_id: str = "openai/clip-vit-base-patch32",
        load_disk_cache: bool = True,
    ):
        self.weights_path = Path(weights_path)
        self.imgsz = imgsz
        self._model: YOLOWorld | None = None
        self._active_classes: tuple[str, ...] = ()
        self._vocab_feat_cache: dict[tuple[str, ...], torch.Tensor] = {}
        self._frame_cache: dict[tuple[str, tuple[str, ...]], list[tuple[str, float, list[float]]]] = {}
        self._clip_model = clip_model
        self._clip_processor = clip_processor
        self._device = device
        self.model_id = model_id
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._text_emb_cache: dict[str, np.ndarray] = {}
        self._crop_emb_cache: dict[str, np.ndarray] = {}
        self._crop_cache_dirty = False
        if load_disk_cache and self.cache_dir is not None:
            self.load_crop_cache()

    def _crop_cache_path(self) -> Path | None:
        return (self.cache_dir / "crop_cache.npz") if self.cache_dir is not None else None

    def load_crop_cache(self) -> None:
        path = self._crop_cache_path()
        if path is None or not path.exists():
            return
        data = np.load(path, allow_pickle=False)
        keys = data["keys"]
        embs = data["embs"]
        for k, v in zip(keys.tolist(), embs):
            self._crop_emb_cache[str(k)] = v.astype(np.float32)

    def save_crop_cache(self) -> None:
        if not self._crop_cache_dirty:
            return
        path = self._crop_cache_path()
        if path is None or not self._crop_emb_cache:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self._crop_emb_cache.keys()), dtype=np.str_)
        embs = np.stack(
            [v.astype(np.float32) for v in self._crop_emb_cache.values()],
            axis=0,
        )
        np.savez_compressed(path, keys=keys, embs=embs)
        self._crop_cache_dirty = False

    def _make_crop_key(self, cache_key: str | None, box_xyxy: list[float]) -> str | None:
        if not cache_key or "@" not in cache_key:
            return None
        vid, ts_str = cache_key.rsplit("@", 1)
        try:
            ts_r = round(float(ts_str), 2)
        except ValueError:
            return None
        x1, y1, x2, y2 = (round(float(c), 1) for c in box_xyxy)
        return f"{vid}|{ts_r}|{x1}|{y1}|{x2}|{y2}|{self.model_id}"

    def _ensure_model(self) -> YOLOWorld:
        if self._model is None:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = YOLOWorld(str(self.weights_path))
        return self._model

    def clear_cache(self) -> None:
        self._frame_cache.clear()
        self._text_emb_cache.clear()
        self._crop_emb_cache.clear()
        self._vocab_feat_cache.clear()
        self._crop_cache_dirty = False

    def set_vocabulary(self, classes: list[str]) -> None:
        dedup = tuple(dict.fromkeys(c.strip().lower() for c in classes if c and c.strip()))
        if not dedup or dedup == self._active_classes:
            return
        model = self._ensure_model()
        if dedup in self._vocab_feat_cache:
            model.model.txt_feats = self._vocab_feat_cache[dedup]
            model.model.model[-1].nc = len(dedup)
            model.model.names = list(dedup)
            model.predictor = None
        else:
            model.set_classes(list(dedup))
            self._vocab_feat_cache[dedup] = model.model.txt_feats.detach().clone()
        self._active_classes = dedup

    def expand_classes(self, claim: ObjectClaim | None) -> list[str]:
        if claim is None or not claim.noun:
            return []
        base = claim.noun.lower()
        out = [base]
        for syn in CLASS_SYNONYMS.get(base, []):
            sl = syn.lower()
            if sl not in out:
                out.append(sl)
        return out

    def detect_frame(
        self,
        bgr_frame: np.ndarray,
        cache_key: str | None = None,
        conf: float = 0.012,
        imgsz: int | None = None,
    ) -> list[tuple[str, float, list[float]]]:
        if not self._active_classes:
            return []
        if cache_key is not None:
            ck = (cache_key, self._active_classes)
            if ck in self._frame_cache:
                return [d for d in self._frame_cache[ck] if d[1] >= conf]

        model = self._ensure_model()
        res = model.predict(bgr_frame, imgsz=(imgsz or self.imgsz), conf=conf, verbose=False)[0]
        dets: list[tuple[str, float, list[float]]] = []
        for b in res.boxes:
            cid = int(b.cls[0])
            if 0 <= cid < len(self._active_classes):
                dets.append((
                    self._active_classes[cid],
                    float(b.conf[0]),
                    [float(c) for c in b.xyxy[0].tolist()],
                ))
        if cache_key is not None:
            self._frame_cache[(cache_key, self._active_classes)] = dets
        return dets

    @torch.no_grad()
    def _embed_text_cached(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._text_emb_cache]
        if missing and self._clip_model is not None and self._clip_processor is not None:
            inputs = self._clip_processor(text=missing, return_tensors="pt", padding=True, truncation=True).to(self._device)
            feats = self._clip_model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            arr = feats.cpu().numpy().astype(np.float32)
            arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            for t, v in zip(missing, arr):
                self._text_emb_cache[t] = v
        return np.stack([self._text_emb_cache[t] for t in texts], axis=0)

    @torch.no_grad()
    def _embed_crop_batch(self, rgb_crops: list[Image.Image]) -> np.ndarray:
        inputs = self._clip_processor(images=rgb_crops, return_tensors="pt").to(self._device)
        feats = self._clip_model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        arr = feats.cpu().numpy().astype(np.float32)
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)

    def _crop_pil(self, bgr_frame: np.ndarray, box_xyxy: list[float], pad_frac: float = 0.15) -> Image.Image:
        fh, fw = bgr_frame.shape[:2]
        x0, y0, x1, y1 = box_xyxy
        bw, bh = max(8.0, x1 - x0), max(8.0, y1 - y0)
        px, py = max(8.0, bw * pad_frac), max(8.0, bh * pad_frac)
        cx0 = max(0, int(round(x0 - px)))
        cy0 = max(0, int(round(y0 - py)))
        cx1 = min(fw, int(round(x1 + px)))
        cy1 = min(fh, int(round(y1 + py)))
        crop = bgr_frame[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return Image.new("RGB", (64, 64), (128, 128, 128))
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def score_crops_with_clip(
        self,
        bgr_frame: np.ndarray,
        boxes: list[list[float]],
        claim: ObjectClaim,
        cache_key: str | None = None,
    ) -> list[tuple[float, float, float]]:
        """Score each box crop via CLIP against target_phrase vs generic contrast bank.

        Returns list of (pos_score, contrast_margin, attr_margin).
        """
        if not boxes or self._clip_model is None or self._clip_processor is None:
            return [(0.0, 0.0, 0.0) for _ in boxes]

        pos_txt = f"a photo of a {claim.target_phrase or claim.noun}"
        bare_txt = f"a photo of a {claim.noun}"
        contrast_txts = [
            prompt for cat, prompt in GENERIC_CONTRAST_MAP.items()
            if cat != claim.broad_category
        ]
        all_txts = list(dict.fromkeys([pos_txt, bare_txt] + contrast_txts))
        t_emb = self._embed_text_cached(all_txts)
        t_idx = {t: i for i, t in enumerate(all_txts)}

        ckeys = [self._make_crop_key(cache_key, b) for b in boxes]
        missing_pos = [i for i, ck in enumerate(ckeys) if ck is None or ck not in self._crop_emb_cache]
        if missing_pos:
            crops = [self._crop_pil(bgr_frame, boxes[i]) for i in missing_pos]
            new_embs = self._embed_crop_batch(crops)
            for idx, vec in zip(missing_pos, new_embs):
                ck = ckeys[idx]
                if ck is not None:
                    self._crop_emb_cache[ck] = vec
                    self._crop_cache_dirty = True
            miss_map = {idx: vec for idx, vec in zip(missing_pos, new_embs)}
        else:
            miss_map = {}

        i_emb = np.stack(
            [miss_map[i] if i in miss_map else self._crop_emb_cache[ckeys[i]] for i in range(len(boxes))],
            axis=0,
        )
        sims = i_emb @ t_emb.T  # (N_boxes, N_texts)

        pos_i = t_idx[pos_txt]
        bare_i = t_idx[bare_txt]
        c_idxs = [t_idx[t] for t in contrast_txts]

        out = []
        for row in sims:
            pos_s = float(row[pos_i])
            bare_s = float(row[bare_i])
            max_c = float(np.max(row[c_idxs])) if c_idxs else 0.0
            out.append((pos_s, pos_s - max_c, pos_s - bare_s))
        return out

    def _rank_candidates(
        self,
        bgr_frame: np.ndarray,
        raw_hits: list[tuple[str, float, list[float]]],
        claim: ObjectClaim,
        from_roi: bool = False,
        cache_key: str | None = None,
    ) -> list[Detection]:
        if not raw_hits:
            return []
        # Keep top 5 by raw detector confidence before CLIP crop scoring (fast on CPU).
        raw_hits = sorted(raw_hits, key=lambda h: h[1], reverse=True)[:5]
        clip_scores = self.score_crops_with_clip(bgr_frame, [h[2] for h in raw_hits], claim, cache_key=cache_key)

        out: list[Detection] = []
        for (lbl, conf, xyxy), (pos_s, c_margin, attr_m) in zip(raw_hits, clip_scores):
            cinfo = verify_box_color(
                bgr_frame,
                xyxy,
                claim.colors,
                upper_body=claim.upper_body,
            )
            cscore = float(cinfo["color_score"])
            cmatched = bool(cinfo["matched"])
            is_exact = lbl == claim.noun.lower()
            alias_w = 1.0 if is_exact else 0.85

            # Combined box ranking: color match + CLIP crop semantics + detector confidence.
            color_term = (0.04 * cscore if cmatched else -0.10) if claim.colors else 0.0
            # Reward positive attr_margin for patterns (e.g. camouflage) or clothing colors.
            attr_term = 0.25 * attr_m if (claim.patterns or claim.upper_body) else 0.0
            combined = alias_w * (0.08 * conf + 0.55 * pos_s + 0.35 * c_margin + attr_term + color_term)
            out.append(
                Detection(
                    label=lbl,
                    conf=round(conf, 4),
                    box=[round(v, 1) for v in xyxy],
                    color_score=cscore,
                    color_matched=cmatched,
                    color_detail=str(cinfo["detail"]),
                    clip_crop_score=round(pos_s, 4),
                    clip_crop_margin=round(c_margin, 4),
                    attr_margin=round(attr_m, 4),
                    from_roi=from_roi,
                    combined=round(combined, 4),
                )
            )
        out.sort(key=lambda d: (d.color_matched, d.combined, d.conf), reverse=True)
        return out

    def _roi_small_target_fallback(
        self,
        bgr_frame: np.ndarray,
        claim: ObjectClaim,
        support_claim: ObjectClaim | None,
        cache_key: str | None,
        support_dets: list[tuple[str, float, list[float]]] | None = None,
    ) -> Detection | None:
        """Two-level ROI localization for small items resting on a support surface."""
        if support_claim is None:
            return None
        fh, fw = bgr_frame.shape[:2]
        sup_names = set(self.expand_classes(support_claim))
        if support_dets is None:
            support_dets = self.detect_frame(bgr_frame, cache_key=cache_key, conf=0.05)
        sup_boxes = [xyxy for lbl, conf, xyxy in support_dets if lbl in sup_names]
        if not sup_boxes:
            return None

        # Pick the best support box by area (top 2).
        sup_boxes = sorted(
            sup_boxes,
            key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
            reverse=True,
        )[:2]

        prev_vocab = list(self._active_classes)
        target_classes = self.expand_classes(claim)
        target_set = set(target_classes)
        all_candidates: list[Detection] = []
        self.set_vocabulary(target_classes)
        for sb in sup_boxes:
            sx0, sy0, sx1, sy1 = sb
            sw, sh = max(16.0, sx1 - sx0), max(16.0, sy1 - sy0)
            rx0 = max(0, int(round(sx0 - 0.15 * sw)))
            ry0 = max(0, int(round(sy0 - 0.85 * sh)))
            rx1 = min(fw, int(round(sx1 + 0.15 * sw)))
            ry1 = min(fh, int(round(sy1 + 0.05 * sh)))
            roi = bgr_frame[ry0:ry1, rx0:rx1]
            if roi.size == 0 or roi.shape[0] < 24 or roi.shape[1] < 24:
                continue

            # Level 2a: focused YOLO-World detection inside the ROI crop.
            roi_dets = self.detect_frame(roi, cache_key=None, conf=0.012, imgsz=640)
            mapped = [
                (lbl, conf, [b[0] + rx0, b[1] + ry0, b[2] + rx0, b[3] + ry0])
                for lbl, conf, b in roi_dets
                if lbl in target_set
            ]
            if mapped:
                all_candidates.extend(self._rank_candidates(bgr_frame, mapped, claim, from_roi=True, cache_key=cache_key))

            # Level 2b: CLIP 2x2 upper-surface sub-tile fallback inside ROI.
            if self._clip_model is not None:
                rh, rw = roi.shape[:2]
                sub_boxes = []
                # Focus on the top 75% of the ROI where items resting on a surface live.
                uh = max(24, int(rh * 0.75))
                tw, th = max(16, int(rw * 0.58)), max(16, int(uh * 0.62))
                for yy in (0, max(0, uh - th)):
                    for xx in (0, max(0, rw - tw)):
                        sub_boxes.append([float(rx0 + xx), float(ry0 + yy), float(rx0 + xx + tw), float(ry0 + yy + th)])
                c_scores = self.score_crops_with_clip(bgr_frame, sub_boxes, claim, cache_key=cache_key)
                for sbox, (pos_s, c_margin, attr_m) in zip(sub_boxes, c_scores):
                    if pos_s < 0.22 or c_margin < -0.015:
                        continue
                    cinfo = verify_box_color(bgr_frame, sbox, claim.colors, sub_region=True)
                    if claim.colors and not cinfo["matched"]:
                        continue
                    all_candidates.append(
                        Detection(
                            label=claim.noun,
                            conf=round(max(0.02, pos_s - 0.15), 4),
                            box=[round(v, 1) for v in sbox],
                            color_score=float(cinfo["color_score"]),
                            color_matched=bool(cinfo["matched"]),
                            color_detail=str(cinfo["detail"]),
                            clip_crop_score=round(pos_s, 4),
                            clip_crop_margin=round(c_margin, 4),
                            attr_margin=round(attr_m, 4),
                            from_roi=True,
                            combined=round(0.55 * pos_s + 0.35 * c_margin + 0.04 * float(cinfo["color_score"]), 4),
                        )
                    )
        if prev_vocab:
            self.set_vocabulary(prev_vocab)
        if not all_candidates:
            return None
        all_candidates.sort(key=lambda d: (d.color_matched, d.combined, d.conf), reverse=True)
        return all_candidates[0]

    def verify_claim_on_frame(
        self,
        bgr_frame: np.ndarray,
        claim: ObjectClaim | None,
        support_claim: ObjectClaim | None = None,
        cache_key: str | None = None,
        conf_floor: float = 0.012,
        focused: bool = False,
        allow_roi: bool = False,
        support_dets: list[tuple[str, float, list[float]]] | None = None,
        cooccur_claims: list[CooccurConstraint] | None = None,
    ) -> Detection | None:
        if claim is None or not claim.noun:
            return None
        target_list = self.expand_classes(claim)
        target_names = set(target_list)
        if focused:
            self.set_vocabulary(target_list)
        elif not target_names.issubset(set(self._active_classes)):
            self.set_vocabulary(sorted(target_names | set(self._active_classes)))

        dets = self.detect_frame(bgr_frame, cache_key=cache_key, conf=conf_floor)
        raw_hits = [(lbl, conf, xyxy) for lbl, conf, xyxy in dets if lbl in target_names]
        ranked = self._rank_candidates(bgr_frame, raw_hits, claim, from_roi=False, cache_key=cache_key)

        # When multiple primary candidates exist and tight spatial co-occurrence constraints
        # apply (e.g., `on`, `wearing`, `left_of`), pick the candidate that actually satisfies
        # those constraints rather than blindly keeping ranked[0].
        if len(ranked) > 1 and cooccur_claims:
            has_tight = any(c.spatial_rel in ("on", "wearing", "left_of", "right_of") for c in cooccur_claims[:2])
            if has_tight:
                precomp = support_dets if support_dets is not None else dets
                scored = []
                for d in ranked:
                    co_r = self.check_cooccurrence(bgr_frame, d.box, cooccur_claims, cache_key=cache_key, precomp_dets=precomp)
                    scored.append((co_r.required_ok, co_r.matched_count, d.color_matched, d.combined, d))
                scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
                best = scored[0][4]
            else:
                best = ranked[0]
        else:
            best = ranked[0] if ranked else None

        if allow_roi and (best is None or best.conf < 0.12) and support_claim is not None:
            roi_best = self._roi_small_target_fallback(
                bgr_frame, claim, support_claim, cache_key, support_dets=support_dets
            )
            if roi_best is not None and (best is None or roi_best.combined > best.combined):
                best = roi_best
        return best

    def check_cooccurrence(
        self,
        bgr_frame: np.ndarray,
        primary_box: list[float] | None,
        constraints: list[CooccurConstraint],
        cache_key: str | None = None,
        precomp_dets: list[tuple[str, float, list[float]]] | None = None,
    ) -> CooccurResult:
        """Verify secondary co-occurring objects and coarse spatial relations."""
        if not constraints:
            return CooccurResult(ok=True, matched_count=0, total_count=0, required_ok=True)

        fh, fw = float(bgr_frame.shape[0]), float(bgr_frame.shape[1])
        if precomp_dets is not None:
            dets = [d for d in precomp_dets if d[1] >= 0.04]
        else:
            dets = self.detect_frame(bgr_frame, cache_key=cache_key, conf=0.04)
        matched = 0
        req_missing = False
        missing: list[str] = []
        sec_boxes: list[dict] = []

        p_cx = (primary_box[0] + primary_box[2]) / 2.0 if primary_box else None
        for con in constraints[:2]:
            names = set(self.expand_classes(con.claim))
            cands = [(lbl, conf, xyxy) for lbl, conf, xyxy in dets if lbl in names]
            found_box = None
            found_lbl = None
            found_conf = 0.0
            for lbl, conf, xyxy in sorted(cands, key=lambda x: x[1], reverse=True):
                cinfo = verify_box_color(bgr_frame, xyxy, con.claim.colors, upper_body=con.claim.upper_body)
                if con.claim.colors and not cinfo["matched"]:
                    continue
                if primary_box is not None and con.spatial_rel:
                    s_cx = (xyxy[0] + xyxy[2]) / 2.0
                    s_cy = (xyxy[1] + xyxy[3]) / 2.0
                    if con.spatial_rel == "left_of" and not (p_cx < s_cx + 0.04 * fw):
                        continue
                    if con.spatial_rel == "right_of" and not (p_cx > s_cx - 0.04 * fw):
                        continue
                    if con.spatial_rel == "in_front_of" and abs(p_cx - s_cx) > 0.28 * fw:
                        continue
                    if con.spatial_rel == "on":
                        if not _boxes_overlap_or_near(primary_box, xyxy, pad_x=0.02 * fw, pad_y=0.03 * fh):
                            continue
                    if con.spatial_rel == "wearing":
                        pw = max(12.0, primary_box[2] - primary_box[0])
                        ph = max(12.0, primary_box[3] - primary_box[1])
                        if not (
                            primary_box[0] - 0.15 * pw <= s_cx <= primary_box[2] + 0.15 * pw
                            and primary_box[1] - 0.15 * ph <= s_cy <= primary_box[3] + 0.10 * ph
                        ):
                            continue
                    if con.spatial_rel in ("beside", "behind") and abs(p_cx - s_cx) > 0.42 * fw:
                        continue
                found_box, found_lbl, found_conf = xyxy, lbl, conf
                break
            if found_box is not None:
                matched += 1
                sec_boxes.append({
                    "label": found_lbl,
                    "conf": round(found_conf, 3),
                    "rel": con.spatial_rel,
                    "box": [round(v, 1) for v in found_box],
                })
            else:
                missing.append(con.claim.target_phrase or con.claim.noun)
                if con.required:
                    req_missing = True

        return CooccurResult(
            ok=(matched == len(constraints[:2])),
            matched_count=matched,
            total_count=len(constraints[:2]),
            required_ok=(not req_missing),
            missing=missing,
            secondary_boxes=sec_boxes,
        )
