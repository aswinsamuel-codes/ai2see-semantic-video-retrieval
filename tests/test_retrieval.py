"""Automated tests for Stages 1-4 retrieval, grounding, and regression checks.

Run: python -m pytest   (or plain: python tests/test_retrieval.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from main import (
    GRID_COLS,
    GRID_ROWS,
    TILE_SCALE,
    aggregate_scores,
    apply_temporal,
    clean_query,
    cmd_search,
    counterfactuals,
    is_rejected,
    parse_temporal,
    select_diverse_candidates,
    tile_box,
    tile_views,
)
from retrieval.color_verify import verify_box_color
from retrieval.query_parser import CooccurConstraint, ObjectClaim, parse_query
from retrieval.verifier import GENERIC_CONTRAST_MAP, OpenVocabVerifier


def test_clean_query_strips_temporal_clause():
    q = (
        "Show a pedestrian walking left across the foreground "
        "after the bus and bicycle are gone."
    )
    assert clean_query(q) == "a pedestrian walking left across the foreground"


def test_tile_views_cover_frame():
    views = dict(tile_views(Image.new("RGB", (1920, 1080))))
    expected = {"full"} | {
        f"tile{r}{c}" for r in range(GRID_ROWS) for c in range(GRID_COLS)
    }
    assert set(views) == expected
    assert views["full"].size == (1920, 1080)
    assert views["tile00"].size == (224, 224)


def test_aggregate_lets_tile_rescue_small_object():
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
    assert is_rejected(-0.018, -0.011)
    assert not is_rejected(0.008, 0.002)
    assert not is_rejected(0.037, -0.011)
    cfs = counterfactuals("Find a bright yellow school bus")
    assert any("white" in c for c in cfs)


def test_tile_box_is_square_region():
    x0, y0, x1, y1 = tile_box("tile11", 1920, 1080, 480, 270)
    assert abs((x1 - x0) - (y1 - y0)) < 1.0
    assert abs((y1 - y0) - TILE_SCALE * 270) < 1.0
    assert tile_box("full", 1920, 1080, 480, 270) is None


def test_parse_temporal_and_event_order():
    ev, rel, cond = parse_temporal(
        "After bending down over a black bag, show the customer upright again."
    )
    assert rel == "after"
    assert ev == "the customer upright again"
    assert "bending down" in cond

    ev2, rel2, cond2 = parse_temporal(
        "Show the bus crossing in front of the orange lift, before the cyclist appears."
    )
    assert rel2 == "before"
    assert ev2 == "the bus crossing in front of the orange lift"
    assert "cyclist" in cond2

    # Frame 2 (strictly after condition peaks at frame 0 with gap=2) beats frame 0.
    ev_row = np.array([0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    cond_row = np.array([0.40, 0.20, 0.12, 0.12, 0.12], dtype=np.float32)
    tot = apply_temporal(ev_row, cond_row, "after", False, {"V1": (0, 5)}, window=4, gap=2, weight=0.25)
    assert int(np.argmax(tot)) == 2


def test_temporal_anchor_absent_video_penalized():
    ev_row = np.array([0.25, 0.25, 0.25, 0.26, 0.26, 0.26], dtype=np.float32)
    # Anchor appears strongly only in V1 (indices 0..2), never in V2 (3..5).
    cond_row = np.array([0.45, 0.15, 0.12, 0.12, 0.12, 0.12], dtype=np.float32)
    tot = apply_temporal(
        ev_row, cond_row, "after", True, {"V1": (0, 3), "V2": (3, 6)}, window=3, gap=1, weight=0.25
    )
    assert int(np.argmax(tot)) < 3


def test_generic_query_parser_claims():
    p_person_obj = parse_query("Find a person seated on a pink or red bench near a window.")
    assert p_person_obj.primary_claim is not None
    assert p_person_obj.primary_claim.noun == "person"
    assert p_person_obj.support_claim is not None
    assert p_person_obj.support_claim.noun == "bench"
    assert "pink" in p_person_obj.support_claim.colors

    p_subj = parse_query("Find a camouflage-pattern backpack resting on a black bench.")
    assert p_subj.primary_claim is not None
    assert p_subj.primary_claim.noun == "backpack"
    assert "camouflage" in p_subj.primary_claim.patterns

    p_small = parse_query("Show a small red fire hydrant on grass at the edge of a parking lot.")
    assert p_small.primary_claim is not None
    assert p_small.primary_claim.noun == "fire hydrant"
    assert p_small.primary_claim.colors == ["red"]


def test_subject_first_over_props_and_clothing():
    p_disp = parse_query("Find the silver drink dispensers on a table near the gym bleachers.")
    assert p_disp.primary_claim.noun == "drink dispenser"
    assert p_disp.primary_claim.colors == ["silver"]
    assert p_disp.support_claim.noun == "table"

    p_cloth = parse_query("Find a person in a black jacket, green shoes and a high bun bending over a bag.")
    assert p_cloth.primary_claim.noun == "person"
    assert p_cloth.primary_claim.colors == ["black"]
    assert p_cloth.primary_claim.upper_body is True
    assert p_cloth.motion_cue == "down"

    p_rel = parse_query("Find a pedestrian wearing dark clothes, visible to the left of the red SUV.")
    assert p_rel.primary_claim.noun == "person"
    assert any(c.claim.noun == "SUV" and c.spatial_rel == "left_of" for c in p_rel.cooccur_claims)

    p_occ = parse_query("Show the bus crossing in front of the orange lift, before the cyclist appears.")
    assert p_occ.primary_claim.noun == "bus"
    assert any(c.claim.noun == "lift" and c.spatial_rel == "in_front_of" and not c.required for c in p_occ.cooccur_claims)


def test_spike_based_anchor_rejects_flat_background():
    ev_row = np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    # V1 has a real spike (0.42 vs median 0.15); V2 is flat static background (0.28 across all frames).
    cond_row = np.array([0.42, 0.15, 0.15, 0.15, 0.28, 0.28, 0.28, 0.28], dtype=np.float32)
    tot = apply_temporal(ev_row, cond_row, "after", False, {"V1": (0, 4), "V2": (4, 8)}, window=4, gap=2, weight=0.25)
    # V2 must be penalized because v_spike = 0.0 < 0.014 while global std >= 0.008.
    assert float(np.max(tot[4:8])) < float(np.max(tot[0:4])) - 0.10


def test_generic_contrast_bank_excludes_target_category():
    claim = ObjectClaim(noun="person", colors=["red"], broad_category="person", target_phrase="red person")
    kept = [prompt for cat, prompt in GENERIC_CONTRAST_MAP.items() if cat != claim.broad_category]
    assert "a photo of a person" not in kept
    assert "a photo of furniture" in kept
    assert "a photo of a wall" in kept


def test_cooccurrence_spatial_relations():
    verifier = OpenVocabVerifier()
    frame = np.full((1000, 1000, 3), 180, dtype=np.uint8)
    # Pink bench at [400, 300, 600, 400]; seated person overlaps it; standing person is far away at [800, 100, 880, 400].
    pink_bench = ("bench", 0.7, [400.0, 300.0, 600.0, 400.0])
    frame[300:400, 400:600] = (180, 150, 230)  # pink-ish in BGR
    seated = [450.0, 260.0, 540.0, 390.0]
    standing_far = [800.0, 100.0, 880.0, 400.0]
    con_on = CooccurConstraint(
        claim=ObjectClaim(noun="bench", colors=["pink"], broad_category="furniture"),
        spatial_rel="on",
        required=True,
    )
    assert verifier.check_cooccurrence(frame, seated, [con_on], precomp_dets=[pink_bench]).required_ok
    assert not verifier.check_cooccurrence(frame, standing_far, [con_on], precomp_dets=[pink_bench]).required_ok

    # Soft `in_front_of` landmark missing must NOT fail required_ok.
    con_soft = CooccurConstraint(
        claim=ObjectClaim(noun="lift", colors=["orange"]),
        spatial_rel="in_front_of",
        required=False,
    )
    res_soft = verifier.check_cooccurrence(frame, seated, [con_soft], precomp_dets=[])
    assert res_soft.required_ok and not res_soft.ok


def test_select_diverse_candidates():
    scores = np.array([0.40, 0.39, 0.38, 0.37, 0.36, 0.30, 0.25, 0.20], dtype=np.float32)
    keys = [("V1", float(i)) for i in range(5)] + [("V2", 1.0), ("V3", 1.0), ("V4", 1.0)]
    pool = select_diverse_candidates(scores, keys, top_k=4, max_pool=7)
    vids = {keys[i][0] for i in pool}
    assert vids == {"V1", "V2", "V3", "V4"}
    assert len(pool) == 7


def test_color_verify_rejects_wrong_color():
    # Pure white BGR crop must match 'white' and reject 'yellow'.
    white_img = np.full((100, 100, 3), 245, dtype=np.uint8)
    assert verify_box_color(white_img, [0, 0, 100, 100], ["white"])["matched"]
    assert not verify_box_color(white_img, [0, 0, 100, 100], ["yellow"])["matched"]
    # Pure red BGR crop must match 'red'.
    red_img = np.zeros((100, 100, 3), dtype=np.uint8)
    red_img[:, :, 2] = 200
    assert verify_box_color(red_img, [0, 0, 100, 100], ["red"])["matched"]


def test_search_matches_committed_answers():
    if not Path("index/index.json").exists():
        return
    expected = json.loads(Path("answers.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "answers.json"
        cmd_search(SimpleNamespace(index="index", queries="queries.json", out=str(out_path)))
        actual = json.loads(out_path.read_text())
        assert actual == expected


if __name__ == "__main__":
    test_clean_query_strips_temporal_clause()
    test_tile_views_cover_frame()
    test_aggregate_lets_tile_rescue_small_object()
    test_rejection_rule()
    test_tile_box_is_square_region()
    test_parse_temporal_and_event_order()
    test_temporal_anchor_absent_video_penalized()
    test_generic_query_parser_claims()
    test_subject_first_over_props_and_clothing()
    test_spike_based_anchor_rejects_flat_background()
    test_generic_contrast_bank_excludes_target_category()
    test_cooccurrence_spatial_relations()
    test_select_diverse_candidates()
    test_color_verify_rejects_wrong_color()
    test_search_matches_committed_answers()
    print("15 tests passed")
