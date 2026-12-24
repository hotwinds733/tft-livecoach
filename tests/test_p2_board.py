"""Unit and real PC-video tests for Phase 2 P2BoardRecognizer & CausalBoardTracker."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import (
    CausalStateSnapshot,
    FieldObservation,
    InferredAction,
    ObservationStatus,
)
from tft_livecoach.state.board_tracker import CausalBoardTracker
from tft_livecoach.vision.p1_recognizer import P1Recognizer
from tft_livecoach.vision.p2_recognizer import P2BoardObservation, P2BoardRecognizer, UnitObservation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def p2_recognizer() -> P2BoardRecognizer:
    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    p1 = P1Recognizer(roi, cat, enable_dirty_roi_cache=False)
    return P2BoardRecognizer(roi, cat, p1_recognizer=p1)


def test_p2_real_prep_frames_units_stars_items_and_inspect(p2_recognizer: P2BoardRecognizer) -> None:
    fp_liuxu = ROOT / "data/annotations/frames_holdout_v331/liuxu_1_s15_t0632.png"
    fp_xingcha = ROOT / "data/annotations/frames_holdout_v33/xingcha_1_s24_t1158.png"
    if not (fp_liuxu.exists() and fp_xingcha.exists()):
        pytest.skip("Real PC frames not present")

    # 1. liuxu bright neon arena prep frame (with open Unit Inspect panel for 卡特琳娜!)
    obs_l = p2_recognizer.recognize(cv2.imread(str(fp_liuxu)), frame_index=1, timestamp_sec=10.0)
    assert obs_l.phase == "prep"
    assert obs_l.enemy_unit_count == 0
    assert len(obs_l.board_units) == 6  # 5 champs + 1 target dummy
    assert len(obs_l.bench_units) == 1
    assert obs_l.bench_units[0].bench_slot == 7
    assert sum(1 for u in obs_l.board_units if u.star_level == 2) == 3
    # Carry with 3 equipped items detected directly below mana bar
    assert any(len(u.equipped_items) == 3 for u in obs_l.board_units)
    # Right-side Unit Inspect panel reads 卡特琳娜
    assert obs_l.unit_inspect.panel_open is True
    assert obs_l.unit_inspect.champion_name == "卡特琳娜"
    assert obs_l.latency_ms < 300.0

    # 2. xingcha 4-2 prep frame (7/7 board + 6 bench = 13 units, 4 two-star board units)
    obs_x = p2_recognizer.recognize(cv2.imread(str(fp_xingcha)), frame_index=2, timestamp_sec=20.0)
    assert obs_x.phase == "prep"
    assert len(obs_x.board_units) == 7
    assert len(obs_x.bench_units) == 6
    assert sum(1 for u in obs_x.board_units if u.star_level == 2) == 4
    assert obs_x.unit_inspect.panel_open is False
    assert obs_x.latency_ms < 220.0


def test_p2_real_combat_phase_detection_and_causal_freeze(p2_recognizer: P2BoardRecognizer) -> None:
    fp_prep = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s24_t1100.png"
    fp_combat = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s22_t1018.png"
    if not (fp_prep.exists() and fp_combat.exists()):
        pytest.skip("Real fanta frames not present")

    tracker = CausalBoardTracker()
    obs_prep = p2_recognizer.recognize(cv2.imread(str(fp_prep)), frame_index=1, timestamp_sec=100.0)
    assert obs_prep.phase == "prep"
    assert len(obs_prep.board_units) == 7
    assert len(obs_prep.bench_units) == 7

    tracked_prep = tracker.update(obs_prep)
    assert tracked_prep.roster_status == ObservationStatus.OBSERVED
    assert tracked_prep.confirmed_at_ts == 100.0

    # Next frame is combat: tracker MUST carry forward prep board (7 board + 7 bench) instead of overwriting!
    obs_combat = p2_recognizer.recognize(cv2.imread(str(fp_combat)), frame_index=2, timestamp_sec=110.0)
    assert obs_combat.phase == "combat"
    assert obs_combat.enemy_unit_count >= 3

    tracked_combat = tracker.update(obs_combat)
    assert tracked_combat.phase == "combat"
    assert tracked_combat.roster_status == ObservationStatus.INFERRED
    assert tracked_combat.confirmed_at_ts == 100.0
    assert "prep_board_carry_forward" in tracked_combat.roster_source
    assert len(tracked_combat.board_units) == 7
    assert len(tracked_combat.bench_units) == 7


def test_causal_shop_buy_binding_and_drag_tracking() -> None:
    tracker = CausalBoardTracker(buy_bind_window_sec=3.0)
    feat_camille = [0.5, 0.5, 0.5, 0.5]

    # t=10.0s: empty bench, 1 board unit
    p2_t0 = P2BoardObservation(
        frame_index=1,
        timestamp_sec=10.0,
        phase="prep",
        board_units=[
            UnitObservation(zone="board", hex_row=0, hex_col=3, cx_norm=0.5, cy_norm=0.35, star_level=1, appearance_feat=[1.0, 0.0, 0.0, 0.0])
        ],
        bench_units=[],
    )
    tracker.update(p2_t0)

    # t=11.0s: player buys 卡蜜尔 in shop, and a 1* unit appears in bench_slot=2
    p0_buy = CausalStateSnapshot(
        frame_index=2,
        timestamp_sec=11.0,
        level=FieldObservation(value=4, status=ObservationStatus.OBSERVED, confidence=0.95),
        inferred_actions=[
            InferredAction(
                timestamp_sec=11.0,
                frame_index=2,
                action_type="buy",
                details={"slot": 1, "champion_name": "卡蜜尔", "champion_id": "DA_Camille19", "cost": 2},
            )
        ],
    )
    p2_t1 = P2BoardObservation(
        frame_index=2,
        timestamp_sec=11.0,
        phase="prep",
        board_units=p2_t0.board_units,
        bench_units=[
            UnitObservation(zone="bench", bench_slot=2, cx_norm=0.33, cy_norm=0.66, star_level=1, appearance_feat=feat_camille)
        ],
    )
    res1 = tracker.update(p2_t1, p0_snap=p0_buy)
    assert len(res1.bench_units) == 1
    assert res1.bench_units[0].champion_name == "卡蜜尔"
    assert res1.bench_units[0].identity_status == ObservationStatus.INFERRED
    assert res1.bench_units[0].identity_source == "causal_shop_buy_binding"
    # Level 4 with only 1 unit on board & 1 on bench -> under-cap warning!
    assert any("人口未上满" in w for w in res1.warnings)

    # t=12.0s: player drags 卡蜜尔 from bench[2] onto board hex(1, 4) -> identity MUST follow!
    p2_t2 = P2BoardObservation(
        frame_index=3,
        timestamp_sec=12.0,
        phase="prep",
        board_units=[
            p2_t0.board_units[0],
            UnitObservation(zone="board", hex_row=1, hex_col=4, cx_norm=0.60, cy_norm=0.41, star_level=1, appearance_feat=feat_camille),
        ],
        bench_units=[],
    )
    res2 = tracker.update(p2_t2)
    moved = [u for u in res2.board_units if u.hex_row == 1 and u.hex_col == 4][0]
    assert moved.champion_name == "卡蜜尔"
    assert "tracked_move(bench->board)" in moved.identity_source

    # Causality violation check
    with pytest.raises(ValueError, match="Causality violation"):
        tracker.update(p2_t2.model_copy(update={"timestamp_sec": 11.5}))


def test_p2_crop_3d_sprite_and_missing_onnx_graceful() -> None:
    import numpy as np

    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    rec = P2BoardRecognizer(roi, cat, p1_recognizer=None, models_dir=ROOT / "models/_nonexistent_p2_")
    assert rec.unit_3d_onnx.available is False

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    patch = P2BoardRecognizer.crop_3d_sprite(dummy_frame, 0.50, 0.50, 1280, 720, 0, 0)
    assert patch is not None
    assert patch.shape[0] >= 75 and patch.shape[1] >= 80
    assert P2BoardRecognizer.crop_3d_sprite(dummy_frame, 0.999, 0.999, 1280, 720, 0, 0) is None


def test_p2_trait_prior_promotes_matching_board_champion(p2_recognizer: P2BoardRecognizer) -> None:
    # Visual Top-2 is ambiguous: DrMundo (0.36, 0 matching traits) vs Ahri (0.28, matches K/DA + 编舞师!)
    raw = [("DA_DrMundo19", 0.36), ("DA_19_Ahri", 0.28), ("DA_Leona19", 0.12)]
    reranked, used = p2_recognizer.apply_trait_prior(raw, {"K/DA", "编舞师"})
    assert used is True
    assert reranked[0][0] == "DA_19_Ahri"
    assert reranked[0][1] > 0.60


def test_causal_board_tracker_multiframe_voting_and_priority_guard() -> None:
    from tft_livecoach.vision.p1_recognizer import P1Observation, TraitObservation

    cat = TFTCatalog(ROOT / "data/static/ddragon")
    tracker = CausalBoardTracker(catalog=cat)
    p1_kda = P1Observation(
        frame_index=1,
        timestamp_sec=10.0,
        traits=[
            TraitObservation(row_index=0, status=ObservationStatus.OBSERVED, trait_name="K/DA", count=3, active=True),
            TraitObservation(row_index=1, status=ObservationStatus.OBSERVED, trait_name="编舞师", count=2, active=True),
        ],
    )
    # Frame 1: board hex (3,3) is visually uncertain (top1=0.35), below single-frame lock without prior
    u_f1 = UnitObservation(
        zone="board",
        hex_row=3,
        hex_col=3,
        cx_norm=0.50,
        cy_norm=0.54,
        star_level=2,
        appearance_feat=[0.6, 0.6, 0.4, 0.2],
        top_candidates=[("DA_DrMundo19", 0.33), ("DA_19_Ahri", 0.29), ("DA_Garen19", 0.12)],
    )
    res1 = tracker.update(
        P2BoardObservation(frame_index=1, timestamp_sec=10.0, phase="prep", board_units=[u_f1]),
        p1_obs=p1_kda,
    )
    # Frame 2: consistent observation -> multi-frame EMA voting + trait prior locks 阿狸!
    res2 = tracker.update(
        P2BoardObservation(frame_index=2, timestamp_sec=11.0, phase="prep", board_units=[u_f1.model_copy()]),
        p1_obs=p1_kda,
    )
    assert res2.board_units[0].champion_id == "DA_19_Ahri"
    assert res2.board_units[0].champion_name == "阿狸"
    assert "trait_prior+vote" in res2.board_units[0].identity_source
    assert res2.board_units[0].identity_confidence >= 0.60

    # Priority guard: a unit already locked by causal_shop_buy_binding MUST NOT be overwritten by noisy 3D visual
    u_shop = UnitObservation(
        zone="bench",
        bench_slot=1,
        cx_norm=0.27,
        cy_norm=0.66,
        star_level=1,
        champion_id="DA_Ezreal19",
        champion_name="伊泽瑞尔",
        identity_status=ObservationStatus.INFERRED,
        identity_source="causal_shop_buy_binding",
        identity_confidence=0.85,
        appearance_feat=[0.1, 0.9, 0.1, 0.1],
        top_candidates=[("DA_Leona19", 0.92), ("DA_Ezreal19", 0.05)],
    )
    res3 = tracker.update(
        P2BoardObservation(
            frame_index=3,
            timestamp_sec=12.0,
            phase="prep",
            board_units=[u_f1.model_copy()],
            bench_units=[u_shop],
        ),
        p1_obs=p1_kda,
    )
    assert res3.bench_units[0].champion_name == "伊泽瑞尔"
    assert res3.bench_units[0].identity_source == "causal_shop_buy_binding"


