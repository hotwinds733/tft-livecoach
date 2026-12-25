"""Unit and real-frame end-to-end tests for Phase 2 TacticalCoach + Verified Set 19 Item Recipes."""

from __future__ import annotations

import json
from itertools import combinations_with_replacement
from pathlib import Path

import cv2
import pytest

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.coach.item_recipes import (
    BASE_COMPONENTS,
    CORE_RECIPES,
    recommend_item_slams,
)
from tft_livecoach.coach.tactical_coach import TacticalCoach
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import (
    FieldObservation,
    ObservationStatus,
    P0Observation,
    ShopSlotObservation,
    ShopSlotState,
)
from tft_livecoach.state.causal_tracker import CausalGameStateTracker
from tft_livecoach.vision.p0_recognizer import P0Recognizer
from tft_livecoach.vision.p1_recognizer import P1Recognizer

ROOT = Path(__file__).resolve().parents[1]


def test_all_36_core_recipes_exist_in_ddragon_16241() -> None:
    dd = json.loads((ROOT / "data/static/ddragon/tft-item.json").read_text(encoding="utf-8"))["data"]
    assert len(BASE_COMPONENTS) == 8
    for cid, cname in BASE_COMPONENTS.items():
        assert cid in dd and dd[cid]["name"] == cname

    assert len(CORE_RECIPES) == 36
    seen_pairs = set()
    for r in CORE_RECIPES:
        assert r.item_id in dd, f"Missing {r.item_id} in Data Dragon"
        assert dd[r.item_id]["name"] == r.item_name
        pair = tuple(sorted((r.comp_a, r.comp_b)))
        seen_pairs.add(pair)
    expected_pairs = {tuple(sorted(p)) for p in combinations_with_replacement(BASE_COMPONENTS.keys(), 2)}
    assert seen_pairs == expected_pairs


def test_item_slam_recommender_synergy_and_tempo() -> None:
    # Rod + Bow + Belt on AD board -> Guinsoo / Morello / Nashor
    slams = recommend_item_slams(
        ["DA_Component_NeedlesslyLargeRod", "DA_Component_RecurveBow", "DA_Component_GiantsBelt"],
        active_trait_names=["迅击鼓手", "花式射手"],
        stage="2-3",
        hp=88,
    )
    assert len(slams) == 3
    assert slams[0].item_name == "鬼索的狂暴之刃"
    assert set(slams[0].component_names) == {"无用大棒", "反曲之弓"}


def test_tactical_coach_panic_all_in_and_interest_breakpoints() -> None:
    coach = TacticalCoach(ROOT / "data/static/ddragon")

    # Case A: Low HP (20) with 38 gold -> must trigger all_in_panic
    obs_panic = P0Observation(
        frame_index=1,
        timestamp_sec=10.0,
        stage=FieldObservation(value="5-1", status=ObservationStatus.OBSERVED, confidence=0.95),
        gold=FieldObservation(value=38, status=ObservationStatus.OBSERVED, confidence=0.95),
        level=FieldObservation(value=8, status=ObservationStatus.OBSERVED, confidence=0.95),
        hp=FieldObservation(value=20, status=ObservationStatus.OBSERVED, confidence=0.95),
    )
    adv_panic = coach.advise(obs_panic)
    assert adv_panic.economy_action == "all_in_panic"
    assert adv_panic.warnings
    assert adv_panic.latency_ms < 5.0

    # Case B: 28 gold on 2-4 -> only 2 gold away from 30 interest
    obs_econ = P0Observation(
        frame_index=2,
        timestamp_sec=20.0,
        stage=FieldObservation(value="2-4", status=ObservationStatus.OBSERVED, confidence=0.95),
        gold=FieldObservation(value=28, status=ObservationStatus.OBSERVED, confidence=0.95),
        level=FieldObservation(value=4, status=ObservationStatus.OBSERVED, confidence=0.95),
        hp=FieldObservation(value=84, status=ObservationStatus.OBSERVED, confidence=0.95),
        shop=[
            ShopSlotObservation(slot_index=0, state=ShopSlotState.CHAMPION, status=ObservationStatus.OBSERVED, champion_name="巴德", cost=3),
            ShopSlotObservation(slot_index=1, state=ShopSlotState.CHAMPION, status=ObservationStatus.OBSERVED, champion_name="巴德", cost=3),
            ShopSlotObservation(slot_index=2, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED),
            ShopSlotObservation(slot_index=3, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED),
            ShopSlotObservation(slot_index=4, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED),
        ],
    )
    adv_econ = coach.advise(obs_econ)
    assert adv_econ.economy_action == "save_interest"
    assert adv_econ.interest_gold == 2
    assert adv_econ.gold_to_next_interest == 2
    assert any(h.tag == "shop_pair" and h.champion_name == "巴德" for h in adv_econ.shop_highlights)


def test_end_to_end_p0_p1_coach_on_real_pc_frames() -> None:
    fp_items = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s24_t1100.png"
    fp_aug = ROOT / "data/annotations/frames_holdout_v31/tmeng_1_s02_t0138.png"
    if not (fp_items.exists() and fp_aug.exists()):
        pytest.skip("Real PC calibration frames not present")

    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    p0 = P0Recognizer(roi, cat)
    p1 = P1Recognizer(roi, cat, ocr=p0.ocr, enable_dirty_roi_cache=False)
    coach = TacticalCoach(ROOT / "data/static/ddragon")
    tracker = CausalGameStateTracker()

    # 1. Normal gameplay frame with 4 components + Remover -> recommends immediate slam!
    img1 = cv2.imread(str(fp_items))
    obs0 = p0.recognize(img1, frame_index=1, timestamp_sec=100.0, source_id="e2e_fanta")
    obs1 = p1.recognize(img1, frame_index=1, timestamp_sec=100.0, source_id="e2e_fanta")
    snap = tracker.update(obs0, p1_obs=obs1)
    assert snap.p1.status == ObservationStatus.OBSERVED
    adv1 = coach.advise(snap, obs1)
    assert adv1.latency_ms < 5.0
    assert adv1.has_remover is True
    assert len(adv1.item_slams) >= 2
    assert any(s.item_name in {"纳什之牙", "狂徒铠甲", "莫雷洛秘典", "鬼索的狂暴之刃"} for s in adv1.item_slams)
    assert any("散件" in w for w in adv1.warnings)

    # 2. Augment 3-choice modal frame -> triggers ranked AugmentModalAdvice!
    img2 = cv2.imread(str(fp_aug))
    obs0_a = p0.recognize(img2, frame_index=2, timestamp_sec=110.0, source_id="e2e_tmeng")
    obs1_a = p1.recognize(img2, frame_index=2, timestamp_sec=110.0, source_id="e2e_tmeng")
    adv2 = coach.advise(obs0_a, obs1_a)
    assert adv2.augment_advice is not None
    assert len(adv2.augment_advice.cards) == 3
    assert adv2.augment_advice.recommended_name is not None
    assert adv2.latency_ms < 5.0
