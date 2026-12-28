"""Grounded contact-sheet renderer with tight detector boxes, secondary anchors, and zoom insets."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def _read_frame_rgb(path: Path, time_s: float) -> Image.Image:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No frame at {time_s}s in {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _tile_rect(view: str, fw: int, fh: int, cols: int, rows: int, scale: float):
    if not view or not view.startswith("tile") or len(view) != 6:
        return None
    r, c = int(view[4]), int(view[5])
    if r >= rows or c >= cols:
        return None
    side = int(min(fw, fh) * scale)
    xs = [0] if cols == 1 else [int(round(i * (fw - side) / (cols - 1))) for i in range(cols)]
    ys = [0] if rows == 1 else [int(round(i * (fh - side) / (rows - 1))) for i in range(rows)]
    x, y = xs[c], ys[r]
    return x, y, x + side, y + side


def render_grounded_sheet(
    answers_path: str | Path,
    debug_path: str | Path,
    queries_path: str | Path,
    videos_dir: str | Path,
    out_path: str | Path,
    grid_cols: int = 4,
    grid_rows: int = 2,
    tile_scale: float = 0.55,
) -> None:
    answers = json.loads(Path(answers_path).read_text())
    debug_rows = {r["id"]: r for r in json.loads(Path(debug_path).read_text())}
    queries = {q["id"]: q["text"] for q in json.loads(Path(queries_path).read_text())}
    vdir = Path(videos_dir)

    thumb_w, thumb_h, label_h = 560, 315, 86
    cols = 2
    rows = (len(answers) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)

    for i, ans in enumerate(answers):
        qid = ans["id"]
        dbg = debug_rows.get(qid, {})
        found = ans.get("status") == "FOUND"
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + label_h)
        vid = ans.get("video_id") or dbg.get("candidate_video_id")
        ts = ans.get("time_s") if "time_s" in ans else dbg.get("candidate_time_s")
        sc = ans.get("score") if "score" in ans else dbg.get("score")

        if vid is not None and ts is not None:
            vpath = next(vdir.glob(f"{vid}.*"))
            frame = _read_frame_rgb(vpath, float(ts))
            fw, fh = frame.size
            thumb = frame.resize((thumb_w, thumb_h))
            sheet.paste(thumb, (x, y))
            sx, sy = thumb_w / fw, thumb_h / fh

            # Draw secondary co-occurrence anchor boxes in thin cyan.
            for sb in dbg.get("secondary_boxes") or []:
                sbox = sb.get("box")
                if sbox and len(sbox) == 4:
                    rx0, ry0 = x + sbox[0] * sx, y + sbox[1] * sy
                    rx1, ry1 = x + sbox[2] * sx, y + sbox[3] * sy
                    draw.rectangle([rx0, ry0, rx1, ry1], outline=(0, 220, 255), width=2)
                    slbl = f"anchor:{sb.get('label')}"
                    draw.text((max(x + 4, rx0), max(y + 4, ry0 - 12)), slbl, fill=(0, 220, 255))

            det_box = dbg.get("det_box")
            det_lbl = dbg.get("det_label")
            det_conf = dbg.get("det_conf")
            color_score = dbg.get("color_score")
            if det_box and len(det_box) == 4:
                bx0, by0, bx1, by1 = det_box
                tx0, ty0 = x + bx0 * sx, y + by0 * sy
                tx1, ty1 = x + bx1 * sx, y + by1 * sy
                box_col = (255, 220, 0) if found else (255, 100, 0)
                for wdt in range(3):
                    draw.rectangle([tx0 - wdt, ty0 - wdt, tx1 + wdt, ty1 + wdt], outline=box_col)
                c_part = f" c={color_score:.2f}" if isinstance(color_score, (int, float)) and dbg.get("target_colors") else ""
                roi_part = " ROI" if dbg.get("det_from_roi") else ""
                tag = f"{det_lbl} {det_conf:.2f}{c_part}{roi_part}"
                tw = max(70, 6 * len(tag) + 10)
                ly = max(y + 4, ty0 - 20)
                lx = min(max(x + 4, tx0), x + thumb_w - tw - 4)
                draw.rectangle([lx, ly, lx + tw, ly + 18], fill=box_col)
                draw.text((lx + 4, ly + 3), tag, fill="black")

                # Small-object zoom inset (area < 8% of frame area).
                box_area = max(1.0, (bx1 - bx0) * (by1 - by0))
                if box_area / (fw * fh) < 0.08:
                    pad = max(24.0, 0.45 * max(bx1 - bx0, by1 - by0))
                    cx0 = max(0, int(round(bx0 - pad)))
                    cy0 = max(0, int(round(by0 - pad)))
                    cx1 = min(fw, int(round(bx1 + pad)))
                    cy1 = min(fh, int(round(by1 + pad)))
                    crop = frame.crop((cx0, cy0, cx1, cy1)).resize((132, 132), Image.Resampling.BICUBIC)
                    ix = x + thumb_w - 140 if (bx0 + bx1) / 2 < fw / 2 else x + 8
                    iy = y + 8
                    sheet.paste(crop, (ix, iy))
                    cd = ImageDraw.Draw(sheet)
                    isx = 132.0 / max(1, cx1 - cx0)
                    isy = 132.0 / max(1, cy1 - cy0)
                    cd.rectangle(
                        [ix + (bx0 - cx0) * isx, iy + (by0 - cy0) * isy,
                         ix + (bx1 - cx0) * isx, iy + (by1 - cy0) * isy],
                        outline=box_col, width=2,
                    )
                    for wdt in range(2):
                        cd.rectangle([ix - wdt, iy - wdt, ix + 132 + wdt, iy + 132 + wdt], outline="white")
                    cd.rectangle([ix, iy + 116, ix + 48, iy + 132], fill=(0, 0, 0))
                    cd.text((ix + 4, iy + 119), "ZOOM", fill=box_col)
            else:
                tview = dbg.get("best_tile", "")
                rect = _tile_rect(tview, fw, fh, grid_cols, grid_rows, tile_scale)
                if rect is not None:
                    tx0, ty0, tx1, ty1 = x + rect[0] * sx, y + rect[1] * sy, x + rect[2] * sx, y + rect[3] * sy
                    draw.rectangle([tx0, ty0, tx1, ty1], outline=(255, 110, 0), width=2)
                    draw.rectangle([tx0 + 2, ty0 + 2, tx0 + 136, ty0 + 20], fill=(255, 110, 0))
                    draw.text((tx0 + 6, ty0 + 5), f"NO DETECTION ({tview})", fill="black")
                else:
                    draw.rectangle([x + 8, y + 8, x + 118, y + 26], fill=(255, 110, 0))
                    draw.text((x + 12, y + 11), "NO DETECTION", fill="black")

            header = f"{qid}  {ans['status']}  {vid} @ {ts}s  score={sc}"
        else:
            draw.rectangle([x, y, x + thumb_w, y + thumb_h], fill=(220, 220, 220))
            header = f"{qid}  {ans['status']}  (no candidate)"

        border_col = (0, 140, 0) if found else (200, 0, 0)
        bg_col = (232, 246, 232) if found else (252, 232, 232)
        for wdt in range(5):
            draw.rectangle([x + wdt, y + wdt, x + thumb_w - 1 - wdt, y + thumb_h - 1 - wdt], outline=border_col)
        draw.rectangle([x, y + thumb_h, x + thumb_w, y + thumb_h + label_h], fill=bg_col)
        draw.text((x + 8, y + thumb_h + 6), header, fill=border_col)
        draw.text((x + 8, y + thumb_h + 26), queries.get(qid, "")[:88], fill="black")
        reason = str(dbg.get("reason", ""))[:92]
        draw.text((x + 8, y + thumb_h + 46), reason, fill=(60, 60, 60))
        leg = "FOUND: yellow=primary, cyan=anchor (+zoom if <8%)" if found else "NOT_FOUND: rejected candidate (+reason)"
        draw.text((x + 8, y + thumb_h + 66), leg, fill=border_col)

    sheet.save(out_path, quality=92)
    print(f"Wrote {out_path}")
