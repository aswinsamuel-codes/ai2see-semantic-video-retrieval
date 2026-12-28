"""Small automated tests for failures investigated in Stages 1-2.

Run: python -m pytest test_retrieval.py   (or plain: python test_retrieval.py)
"""
from pathlib import Path
from PIL import Image

from main import (aggregate_scores, apply_temporal, clean_query, cmd_search,
                  counterfactuals, is_rejected, parse_temporal, tile_box,
                  tile_views)


def test_clean_query_strips_temporal_clause():
    # Stage 1 Q05 failure: CLIP matched the bus in "...after the bus
    # and bicycle are gone" instead of the pedestrian.
    q = ("Show a pedestrian walking left across the foreground "
         "after the bus and bicycle are gone.")
    assert clean_query(q) == "a pedestrian walking left across the foreground"


def test_tile_views_cover_frame():
    views = dict(tile_views(Image.new("RGB", (1920, 1080))))
    assert set(views) == {"full"} | {f"tile{r}{c}" for r in range(2) for c in range(3)}
    assert views["full"].size == (1920, 1080)
    # Tiles must be smaller than the frame (higher effective resolution
    # after CLIP's 224px resize) but overlap, not partition.
    assert views["tile00"].size == (224, 224)


def test_aggregate_lets_tile_rescue_small_object():
    # Stage 2 Q08 failure mode: dispensers are tiny in the full frame
    # (weak full score) but strong in one tile; a wrong video with a
    # moderate full-frame score must not win.
    frames = [
        {"video_id": "V3", "time_s": 5.0, "view": "full"},
        {"video_id": "V3", "time_s": 5.0, "view": "bl"},
        {"video_id": "V2", "time_s": 44.0, "view": "full"},
        {"video_id": "V2", "time_s": 44.0, "view": "tl"},
    ]
    sims = [0.18, 0.34, 0.222, 0.23]
    scores = aggregate_scores(sims, frames)
    assert max(scores, key=scores.get) == ("V3", 5.0)


def test_rejection_rule():
    # Stage 3: absent near-miss (yellow bus, white bus in footage)
    # has strongly negative colour diff; genuine matches do not.
    assert is_rejected(-0.018, -0.011)
    assert not is_rejected(0.008, 0.002)
    assert not is_rejected(0.037, -0.011)
    cfs = counterfactuals("Find a bright yellow school bus")
    assert any("white" in c for c in cfs)


def test_tile_box_is_square_region():
    # Contact-sheet square must be the tile region that scored best:
    # side 75% of frame height, mapped onto the 480x270 thumbnail.
    x0, y0, x1, y1 = tile_box("tile11", 1920, 1080, 480, 270)
    assert abs((x1 - x0) - (y1 - y0)) < 1.0  # square on thumbnail
    assert abs((y1 - y0) - 0.75 * 270) < 1.0
    assert tile_box("full", 1920, 1080, 480, 270) is None


def test_search_matches_committed_answers():
    # Phase 0 regression check: when index/ exists locally, re-running search
    # must match committed answers.json without silent drift.
    import json, tempfile
    from types import SimpleNamespace
    if not Path("index/index.json").exists():
        return
    expected = json.loads(Path("answers.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "answers.json"
        cmd_search(SimpleNamespace(index="index", queries="queries.json", out=str(out_path)))
        actual = json.loads(out_path.read_text())
        assert actual == expected


def test_parse_temporal_and_event_order():
    import numpy as np
    ev, rel, cond = parse_temporal(
        "After bending down over a black bag, show the customer upright again.")
    assert rel == "after"
    assert ev == "the customer upright again"
    assert "bending down" in cond

    ev2, rel2, cond2 = parse_temporal(
        "Show the bus crossing in front of the orange lift, before the cyclist appears.")
    assert rel2 == "before"
    assert ev2 == "the bus crossing in front of the orange lift"
    assert "cyclist" in cond2

    # Frame 1 (after condition peaks at frame 0) must beat frame 0 for 'after'.
    ev_row = np.array([0.25, 0.25, 0.25], dtype=np.float32)
    cond_row = np.array([0.35, 0.15, 0.15], dtype=np.float32)
    tot = apply_temporal(ev_row, cond_row, "after", False, {"V1": (0, 3)}, window=2, weight=0.25)
    assert int(np.argmax(tot)) == 1


if __name__ == "__main__":
    test_clean_query_strips_temporal_clause()
    test_tile_views_cover_frame()
    test_aggregate_lets_tile_rescue_small_object()
    test_rejection_rule()
    test_tile_box_is_square_region()
    test_search_matches_committed_answers()
    test_parse_temporal_and_event_order()
    print("7 tests passed")
