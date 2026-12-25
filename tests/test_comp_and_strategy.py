"""Unit & real CN PC frame tests for Phase 3/4 CompRouteRecommender & StrategicTextAdvisor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import pytest

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.coach.comp_recommender import SET19_COMP_TEMPLATES, CompRouteRecommender
from tft_livecoach.coach.strategic_advisor import StrategicTextAdvisor
from tft_livecoach.coach.tactical_coach import TacticalAdvice, TacticalCoach
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import (
    FieldObservation,
    ObservationStatus,
    P0Observation,
    ShopSlotObservation,
    ShopSlotState,
)
from tft_livecoach.vision.p0_recognizer import P0Recognizer
from tft_livecoach.vision.p1_recognizer import P1Observation, P1Recognizer, TraitObservation
from tft_livecoach.vision.p2_recognizer import P2BoardRecognizer

ROOT = Path(__file__).resolve().parents[1]


def test_all_12_comp_templates_verified_against_official_s19_traits() -> None:
    ct_data = json.loads((ROOT / "data/static/ddragon/s19_champion_traits.json").read_text(encoding="utf-8"))["champions"]
    valid_names = {info["name"] for info in ct_data.values()}
    valid_traits = {tr for info in ct_data.values() for tr in info["traits"]}

    assert len(SET19_COMP_TEMPLATES) == 12
    for tpl in SET19_COMP_TEMPLATES:
        for tr in tpl.core_traits:
            assert tr in valid_traits, f"{tpl.comp_id}: unknown Set 19 trait {tr!r}"
        for u in tpl.core_units + tpl.carry_units + tpl.transition_units:
            assert u in valid_names, f"{tpl.comp_id}: unknown Set 19 champion {u!r}"


def test_comp_recommender_dynamic_routing_and_shop_highlights() -> None:
    coach = TacticalCoach(ddragon_dir=ROOT / "data/static/ddragon")
    p0 = P0Observation(
        frame_index=10,
        timestamp_sec=100.0,
        stage=FieldObservation(value="4-2", status=ObservationStatus.OBSERVED, confidence=0.99),
        gold=FieldObservation(value=44, status=ObservationStatus.OBSERVED, confidence=0.99),
        level=FieldObservation(value=8, status=ObservationStatus.OBSERVED, confidence=0.99),
        hp=FieldObservation(value=62, status=ObservationStatus.OBSERVED, confidence=0.99),
        shop=[
            ShopSlotObservation(slot_index=0, state=ShopSlotState.CHAMPION, status=ObservationStatus.OBSERVED, champion_name="阿狸", cost=4, confidence=0.99),
            ShopSlotObservation(slot_index=1, state=ShopSlotState.CHAMPION, status=ObservationStatus.OBSERVED, champion_name="蕾欧娜", cost=4, confidence=0.99),
            ShopSlotObservation(slot_index=2, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED),
            ShopSlotObservation(slot_index=3, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED),
            ShopSlotObservation(slot_index=4, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED),
        ],
    )
    p1 = P1Observation(
        frame_index=10,
        timestamp_sec=100.0,
        traits=[
            TraitObservation(row_index=0, status=ObservationStatus.OBSERVED, trait_name="K/DA", count=5, active=True),
            TraitObservation(row_index=1, status=ObservationStatus.OBSERVED, trait_name="编舞师", count=3, active=True),
        ],
    )
    adv = coach.advise(p0, p1, p2=None)
    assert adv.is_key_round is True
    assert len(adv.comp_routes) == 3
    assert adv.comp_routes[0].comp_id == "s19_kda_choreo_ahri"
    assert "阿狸" in adv.comp_routes[0].shop_hits
    assert any(h.tag == "comp_core" and h.champion_name == "蕾欧娜" for h in adv.shop_highlights) or any(
        h.champion_name == "阿狸" for h in adv.shop_highlights
    )
    assert adv.latency_ms < 10.0


def test_strategic_text_advisor_key_round_dedup_cooldown_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("DASHSCOPE_API_KEY", "DEEPSEEK_API_KEY", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    advisor = StrategicTextAdvisor(min_interval_sec=30.0, max_calls_per_match=2)

    adv_42 = TacticalAdvice(
        stage="4-2",
        gold=40,
        level=8,
        hp=58,
        is_key_round=True,
        headline="4-2 8人口搜牌锁血",
        economy_summary="4-2 关键回合，建议上8大D找2星4费。",
    )
    # Auto-trigger fires once per key round
    assert advisor.should_auto_trigger("4-2") is True
    assert advisor.should_auto_trigger("4-3") is False
    res_local = advisor.advise(adv_42, manual=False)
    assert res_local.source == "local_fallback"
    assert len(res_local.bullets) >= 1
    assert advisor.should_auto_trigger("4-2") is False

    # 1. Test DashScope / Qwen auto-detection + cooldown cache + per-match safety cap
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dummy-qwen-key")
    advisor.reset_match()
    fake_llm = {
        "summary": "4-2 上8大D锁血转K/DA阿狸",
        "bullets": ["立刻拉8留20金D二星阿狸与蕾欧娜", "备战席先合蓝霸符稳血", "别留无关高费卡吃利息"],
        "risk_alert": None,
    }
    with patch.object(advisor, "_call_openai_compat_rest", return_value=fake_llm) as mock_call:
        r1 = advisor.advise(adv_42, manual=True)
        assert r1.source == "qwen"
        assert r1.model == "qwen-plus"
        assert r1.calls_used_this_match == 1
        assert len(r1.bullets) == 3
        assert mock_call.call_count == 1
        assert mock_call.call_args.kwargs["source"] == "qwen"
        assert "dashscope.aliyuncs.com" in mock_call.call_args.kwargs["base_url"]

        # Immediate second trigger hits cooldown cache (ZERO extra API call!)
        r2 = advisor.advise(adv_42, manual=True)
        assert r2.source == "cache"
        assert r2.trigger_reason == "cooldown_cache"
        assert mock_call.call_count == 1

        # Exhaust per-match safety cap -> automatically falls back locally with ZERO extra API call!
        advisor._last_call_mono = -1e9
        advisor._calls_used = 2
        r3 = advisor.advise(adv_42, manual=True)
        assert r3.source == "local_fallback"
        assert "安全上限" in r3.note
        assert mock_call.call_count == 1

    # 2. Test DeepSeek official API auto-detection when only DEEPSEEK_API_KEY is set
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-ds-key")
    advisor.reset_match()
    with patch.object(advisor, "_call_openai_compat_rest", return_value=fake_llm) as mock_ds:
        rds = advisor.advise(adv_42, manual=True)
        assert rds.source == "deepseek"
        assert rds.model == "deepseek-flash"
        assert mock_ds.call_count == 1
        assert mock_ds.call_args.kwargs["base_url"] == "https://api.deepseek.com"

    # 3. Test backward-compatible Gemini fallback when only GEMINI_API_KEY is set
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gem-key")
    advisor.reset_match()
    with patch.object(advisor, "_call_gemini_rest", return_value=fake_llm) as mock_gem:
        rgem = advisor.advise(adv_42, manual=True)
        assert rgem.source == "gemini"
        assert mock_gem.call_count == 1



def test_real_pc_frames_end_to_end_comp_routes_and_strategic_text() -> None:
    fp = ROOT / "data/annotations/frames_holdout_v33/xingcha_1_s24_t1158.png"
    if not fp.exists():
        pytest.skip("Real xingcha 4-2 PC frame not present")

    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    p0 = P0Recognizer(roi, cat, enable_dirty_roi_cache=False)
    p1 = P1Recognizer(roi, cat, ocr=p0.ocr, enable_dirty_roi_cache=False)
    p2 = P2BoardRecognizer(roi, cat, p1_recognizer=p1)
    coach = TacticalCoach(ddragon_dir=ROOT / "data/static/ddragon")
    strat = StrategicTextAdvisor()

    img = cv2.imread(str(fp))
    o0 = p0.recognize(img, 1, 10.0)
    o1 = p1.recognize(img, 1, 10.0)
    tr_set = {t.trait_name for t in o1.traits if t.status != ObservationStatus.UNKNOWN and t.trait_name}
    o2 = p2.recognize(img, 1, 10.0, active_traits=tr_set)
    adv = coach.advise(o0, o1, o2)
    st = strat.advise(adv, p1=o1, p2=o2, manual=True, force_local=True)

    assert len(adv.comp_routes) == 3
    assert adv.comp_routes[0].fit_score >= 30.0
    assert adv.latency_ms < 10.0
    assert st.source == "local_fallback"
    assert len(st.bullets) >= 2


def test_positioning_advisor_structural_alerts_and_scout_counter_swap() -> None:
    from tft_livecoach.coach.positioning_advisor import analyze_positioning
    from tft_livecoach.state.board_tracker import CausalBoardTracker
    from tft_livecoach.vision.p2_recognizer import (
        EnemyUnitObservation,
        EquippedItemObservation,
        OpponentScoutSummary,
        P2BoardObservation,
        UnitObservation,
    )

    tracker = CausalBoardTracker()
    # 1. Prep frame: Ahri carry on bottom-left (3,0), Leona with 离子火花 on (0,3)
    prep1 = P2BoardObservation(
        frame_index=1,
        timestamp_sec=100.0,
        phase="prep",
        board_units=[
            UnitObservation(
                zone="board", hex_row=0, hex_col=3, cx_norm=0.50, cy_norm=0.35, star_level=2,
                champion_name="蕾欧娜",
                equipped_items=[EquippedItemObservation(slot_index=0, status=ObservationStatus.OBSERVED, item_name="离子火花", confidence=0.9)],
            ),
            UnitObservation(zone="board", hex_row=0, hex_col=2, cx_norm=0.42, cy_norm=0.35, star_level=2, champion_name="孙悟空"),
            UnitObservation(zone="board", hex_row=3, hex_col=0, cx_norm=0.28, cy_norm=0.54, star_level=2, champion_name="阿狸"),
        ],
    )
    t1 = tracker.update(prep1)
    pos1 = analyze_positioning(t1, stage="4-2")
    assert pos1 is not None
    assert pos1.scout_basis == "own_board_geometry_only"
    assert any("离子火花" in tip for tip in pos1.tips)

    # 2. Player scouts opponent board (4 enemies heavily stacked on LEFT, 0 ally units visible)
    scout_frame = P2BoardObservation(
        frame_index=2,
        timestamp_sec=105.0,
        phase="combat",
        enemy_unit_count=5,
        enemy_units=[
            EnemyUnitObservation(cx_norm=0.30, cy_norm=0.22, side="left", depth="back"),
            EnemyUnitObservation(cx_norm=0.34, cy_norm=0.28, side="left", depth="front"),
            EnemyUnitObservation(cx_norm=0.38, cy_norm=0.29, side="left", depth="front"),
            EnemyUnitObservation(cx_norm=0.41, cy_norm=0.24, side="left", depth="back"),
            EnemyUnitObservation(cx_norm=0.62, cy_norm=0.28, side="right", depth="front"),
        ],
        scout_summary=OpponentScoutSummary(
            observed_at_ts=105.0, source="scout_board", total_enemies=5,
            left_count=4, center_count=0, right_count=1, back_left_count=2, back_right_count=0, heavy_side="left",
        ),
    )
    t2 = tracker.update(scout_frame)
    # Own board is preserved via freeze AND scout_summary is attached!
    assert len(t2.board_units) == 3
    assert t2.scout_summary is not None and t2.scout_summary.source == "scout_board"

    # 3. Return to own prep board -> scout_summary carries forward and advises swapping Ahri to bottom-right (3,6)!
    t3 = tracker.update(prep1.model_copy(update={"frame_index": 3, "timestamp_sec": 108.0}))
    pos3 = analyze_positioning(t3, stage="4-2")
    assert pos3 is not None
    assert pos3.scout_basis == "scout_board"
    assert pos3.opponent_heavy_side == "left"
    assert pos3.recommended_carry_corner == "bottom_right(3,6)"
    assert any("(3,6)" in tip for tip in pos3.tips)

    # 4. Structural danger alert: ranged carry accidentally in row 0
    bad_board = P2BoardObservation(
        frame_index=4,
        timestamp_sec=110.0,
        phase="prep",
        board_units=[
            UnitObservation(zone="board", hex_row=0, hex_col=3, cx_norm=0.50, cy_norm=0.35, star_level=2, champion_name="金克丝"),
        ],
    )
    pos_bad = analyze_positioning(bad_board, stage="3-2")
    assert pos_bad is not None
    assert any("金克丝" in al and "前排" in al for al in pos_bad.alerts)


def test_real_pc_combat_to_prep_scout_and_positioning() -> None:
    fp_combat = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s22_t1018.png"
    fp_prep = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s24_t1100.png"
    if not (fp_combat.exists() and fp_prep.exists()):
        pytest.skip("Real fanta combat/prep frames not present")

    from tft_livecoach.coach.positioning_advisor import analyze_positioning
    from tft_livecoach.state.board_tracker import CausalBoardTracker

    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    p2 = P2BoardRecognizer(roi, cat, p1_recognizer=None)
    tracker = CausalBoardTracker(catalog=cat)

    o_combat = p2.recognize(cv2.imread(str(fp_combat)), frame_index=1, timestamp_sec=100.0)
    assert o_combat.phase == "combat"
    assert len(o_combat.enemy_units) >= 3
    assert o_combat.scout_summary is not None
    tracker.update(o_combat)

    o_prep = p2.recognize(cv2.imread(str(fp_prep)), frame_index=2, timestamp_sec=120.0)
    tracked_prep = tracker.update(o_prep)
    assert tracked_prep.scout_summary is not None
    pos = analyze_positioning(tracked_prep, stage="4-1")
    assert pos is not None
    assert pos.scout_basis == "combat_snapshot"
    assert len(pos.tips) >= 1

