"""Tests for Set 19 V19.2 High-Elo Meta Brain & TacticalCoach integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tft_livecoach.coach.item_recipes import recommend_item_slams
from tft_livecoach.coach.meta_brain import HighEloMetaBrain
from tft_livecoach.coach.tactical_coach import TacticalCoach
from tft_livecoach.core.schemas import FieldObservation, ObservationStatus, P0Observation
from tft_livecoach.vision.p1_recognizer import ItemSlotObservation, P1Observation, TraitObservation
from tft_livecoach.vision.p2_recognizer import P2BoardObservation, UnitObservation

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data/static/meta_s19_high_elo.json"


def test_meta_brain_bundle_and_cv_beats_baseline() -> None:
    if not META_PATH.exists():
        pytest.skip("meta_s19_high_elo.json not generated yet")

    raw = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert raw["meta"]["total_matches"] >= 2500
    assert raw["meta"]["total_boards"] >= 20000
    assert "V19.2" in raw["meta"]["patch"]

    cv = raw["placement_model"]["cv_metrics"]
    assert cv["cv_rmse"] < cv["baseline_rmse"]
    assert cv["cv_mae"] < cv["baseline_mae"]
    assert cv["cv_spearman"] > 0.70
    assert cv["cv_top4_accuracy"] > 0.78
    assert "lgbm_cv" in cv

    brain = HighEloMetaBrain(META_PATH)
    assert brain.loaded is True
    assert brain.lgbm_loaded is True
    assert len(brain.items) >= 34
    assert len(brain.champions) >= 80


def test_tactical_coach_uses_v19_2_meta_delta_and_expected_placement() -> None:
    if not META_PATH.exists():
        pytest.skip("meta_s19_high_elo.json not generated yet")

    coach = TacticalCoach(ddragon_dir=ROOT / "data/static/ddragon", meta_stats_path=META_PATH)
    assert coach.meta_brain.loaded is True
    assert coach.meta_brain.lgbm_loaded is True

    p0 = P0Observation(
        frame_index=1,
        timestamp_sec=10.0,
        stage=FieldObservation(value="4-2", status=ObservationStatus.OBSERVED, confidence=0.99),
        gold=FieldObservation(value=42, status=ObservationStatus.OBSERVED, confidence=0.99),
        level=FieldObservation(value=8, status=ObservationStatus.OBSERVED, confidence=0.99),
        hp=FieldObservation(value=64, status=ObservationStatus.OBSERVED, confidence=0.99),
    )
    p1 = P1Observation(
        frame_index=1,
        timestamp_sec=10.0,
        traits=[
            TraitObservation(row_index=0, status=ObservationStatus.OBSERVED, trait_name="K/DA", count=5, active=True),
            TraitObservation(row_index=1, status=ObservationStatus.OBSERVED, trait_name="护卫", count=4, active=True),
        ],
        items=[
            ItemSlotObservation(slot_index=0, state="item", item_id="DA_Component_TearOfTheGoddess", item_name="女神之泪"),
            ItemSlotObservation(slot_index=1, state="item", item_id="DA_Component_BFSword", item_name="暴风大剑"),
            ItemSlotObservation(slot_index=2, state="item", item_id="DA_Component_NeedlesslyLargeRod", item_name="无用大棒"),
        ],
    )
    p2 = P2BoardObservation(
        frame_index=1,
        timestamp_sec=10.0,
        phase="prep",
        board_units=[
            UnitObservation(zone="board", hex_row=3, hex_col=0, cx_norm=0.3, cy_norm=0.7, star_level=2, champion_name="阿狸"),
            UnitObservation(zone="board", hex_row=0, hex_col=3, cx_norm=0.5, cy_norm=0.4, star_level=2, champion_name="蕾欧娜"),
            UnitObservation(zone="board", hex_row=3, hex_col=6, cx_norm=0.7, cy_norm=0.7, star_level=2, champion_name="卡莎"),
        ],
    )

    adv = coach.advise(p0, p1, p2)
    assert adv.expected_placement is not None
    assert 1.5 <= adv.expected_placement <= 7.5
    assert adv.top4_prob_pct is not None
    assert "riot_v19_2_lgbm" in adv.provenance
    assert adv.item_slams
    assert adv.item_slams[0].expected_delta is not None
    assert adv.item_slams[0].meta_avp is not None
    assert adv.comp_routes
    assert any(c.meta_avp is not None for c in adv.comp_routes)
    assert adv.latency_ms < 10.0

    # Also verify standalone recommend_item_slams gracefully works without meta_brain
    no_meta = recommend_item_slams(["DA_Component_BFSword", "DA_Component_TearOfTheGoddess"], ["法师"])
    assert no_meta and no_meta[0].expected_delta is None
