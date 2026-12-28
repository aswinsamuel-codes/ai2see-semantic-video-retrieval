"""HSV/CIELAB crop-level color verification inside detected bounding boxes.

Supports:
  - inner crop trimming (10% margin on large boxes to avoid background bleed)
  - upper_body sub-crop (top 15%-55% height, center 18%-82% width) for person clothing colors
  - sub_region 2x2 quadrant check for items resting on larger surfaces
  - multi-word colors ('light blue', 'dark blue') and 'or' alternatives
"""
from __future__ import annotations

import cv2
import numpy as np


def _color_mask(hsv: np.ndarray, lab: np.ndarray, color: str) -> np.ndarray:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    c = color.lower().strip()
    if c == "red":
        return (((h <= 12) | (h >= 162)) & (s >= 45) & (v >= 35))
    if c == "pink":
        return (
            (((h >= 145) | (h <= 16)) & (s >= 22) & (s <= 170) & (v >= 120))
            | ((a_ch >= 138) & (l_ch >= 120))
        )
    if c == "orange":
        return (h >= 7) & (h <= 26) & (s >= 70) & (v >= 75)
    if c == "yellow":
        return (h >= 20) & (h <= 38) & (s >= 80) & (v >= 110) & (b_ch >= 150)
    if c == "green":
        return (h >= 35) & (h <= 88) & (s >= 35) & (v >= 35)
    if c == "light blue":
        return (h >= 82) & (h <= 130) & (s >= 18) & (s <= 175) & (v >= 95)
    if c in ("dark blue", "blue"):
        return (h >= 90) & (h <= 135) & (s >= 38) & (v >= 30)
    if c == "purple":
        return (h >= 125) & (h <= 160) & (s >= 40) & (v >= 40)
    if c == "white":
        return (s <= 48) & (v >= 170)
    if c in ("silver", "gray", "grey"):
        return (s <= 58) & (v >= 65) & (v <= 238)
    if c in ("black", "dark"):
        return v <= 78
    if c in ("brown", "tan"):
        return (h >= 8) & (h <= 28) & (s >= 35) & (v >= 45) & (v <= 200)
    return np.ones(h.shape, dtype=bool)


MIN_COLOR_FRAC = {
    "red": 0.04,
    "pink": 0.06,
    "orange": 0.06,
    "yellow": 0.06,
    "green": 0.04,
    "light blue": 0.05,
    "dark blue": 0.05,
    "blue": 0.05,
    "purple": 0.05,
    "white": 0.06,
    "silver": 0.10,
    "gray": 0.10,
    "grey": 0.10,
    "black": 0.12,
    "dark": 0.12,
    "brown": 0.08,
    "tan": 0.08,
}


def verify_box_color(
    bgr_frame: np.ndarray,
    box_xyxy: tuple[float, float, float, float] | list[float],
    colors: list[str],
    inner_crop: bool = True,
    sub_region: bool = False,
    upper_body: bool = False,
) -> dict:
    """Measure pixel-fraction support for `colors` inside `box_xyxy`."""
    if not colors:
        return {"color_score": 1.0, "matched": True, "best_color": None, "detail": "no color constraint"}

    fh, fw = bgr_frame.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fw, max(x0 + 1, x1)), min(fh, max(y0 + 1, y1))
    bw, bh = x1 - x0, y1 - y0

    if upper_body and bh >= 24 and bw >= 12:
        # Torso/shirt region: top 15%-55% vertically, central 18%-82% horizontally.
        ny0 = y0 + int(bh * 0.15)
        ny1 = y0 + max(int(bh * 0.15) + 4, int(bh * 0.55))
        nx0 = x0 + int(bw * 0.18)
        nx1 = x0 + max(int(bw * 0.18) + 4, int(bw * 0.82))
        x0, y0, x1, y1 = nx0, ny0, nx1, ny1
    elif inner_crop and bw >= 40 and bh >= 40:
        px, py = int(bw * 0.10), int(bh * 0.10)
        x0, x1 = x0 + px, max(x0 + px + 1, x1 - px)
        y0, y1 = y0 + py, max(y0 + py + 1, y1 - py)

    crop = bgr_frame[y0:y1, x0:x1]
    if crop.size == 0:
        return {"color_score": 0.0, "matched": False, "best_color": colors[0], "detail": "empty crop"}

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    ch, cw = crop.shape[:2]
    best_c, best_frac, best_thr = colors[0], 0.0, MIN_COLOR_FRAC.get(colors[0].lower(), 0.06)
    for c in colors:
        mask = _color_mask(hsv, lab, c)
        frac = float(np.mean(mask))
        if sub_region and ch >= 24 and cw >= 24:
            mh, mw = ch // 2, cw // 2
            q_fracs = [
                float(np.mean(mask[:mh, :mw])),
                float(np.mean(mask[:mh, mw:])),
                float(np.mean(mask[mh:, :mw])),
                float(np.mean(mask[mh:, mw:])),
            ]
            frac = max(frac, max(q_fracs))
        thr = MIN_COLOR_FRAC.get(c.lower(), 0.06)
        if frac > best_frac:
            best_c, best_frac, best_thr = c, frac, thr

    return {
        "color_score": round(best_frac, 4),
        "matched": best_frac >= best_thr,
        "best_color": best_c,
        "threshold": best_thr,
        "detail": f"{best_c}={best_frac*100:.1f}% (min {best_thr*100:.0f}%)",
    }
