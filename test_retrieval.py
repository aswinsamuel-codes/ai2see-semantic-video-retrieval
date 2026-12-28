"""Small automated tests for failures investigated in Stages 1-2.

Run: python -m pytest test_retrieval.py   (or plain: python test_retrieval.py)
"""
from PIL import Image

from main import aggregate_scores, clean_query, tile_views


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


if __name__ == "__main__":
    test_clean_query_strips_temporal_clause()
    test_tile_views_cover_frame()
    test_aggregate_lets_tile_rescue_small_object()
    print("3 tests passed")
