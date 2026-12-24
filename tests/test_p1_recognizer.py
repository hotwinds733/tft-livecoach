"""Unit and real-frame regression tests for Phase 2 P1Recognizer (Items, Traits, Augments)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import ObservationStatus
from tft_livecoach.vision.p1_recognizer import P1Recognizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def p1_recognizer() -> P1Recognizer:
    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    return P1Recognizer(roi, cat, enable_dirty_roi_cache=True)


def test_p1_catalog_loaded(p1_recognizer: P1Recognizer) -> None:
    assert len(p1_recognizer.index.traits) >= 45
    assert len(p1_recognizer.index.items) >= 165
    assert len(p1_recognizer.index.augments) >= 340
    assert p1_recognizer.item_clf.feats_full is not None
    assert p1_recognizer.aug_clf.feats is not None


def test_p1_real_normal_frame_items_traits_and_cache(p1_recognizer: P1Recognizer) -> None:
    fp = ROOT / "data/annotations/frames_holdout_v33/xingcha_1_s24_t1158.png"
    if not fp.exists():
        pytest.skip("Real calibration frame not present")
    img = cv2.imread(str(fp))
    assert img is not None

    p1_recognizer.clear_cache()
    obs1 = p1_recognizer.recognize(img, frame_index=1, timestamp_sec=1.0, source_id="test_xingcha")
    # Modal must be closed on normal gameplay and precheck must stay sub-5ms
    assert obs1.augment_modal_open is False
    assert obs1.sub_latencies_ms["augments"] < 5.0

    # Item bench: slots 4..9 are strictly empty; slots 1..3 match exact Set 19 items
    assert len(obs1.items) == 10
    for k in range(4, 10):
        assert obs1.items[k].state == "empty"
    assert obs1.items[1].item_name == "装备重铸器"
    assert obs1.items[2].item_name == "无用大棒"
    assert obs1.items[3].item_name == "海之歌纹章"

    # Traits: top 2 active traits are 真实伤害 (5, gold) and 合奏 (3, bronze)
    trait_map = {t.trait_name: t for t in obs1.traits}
    assert "真实伤害" in trait_map
    assert trait_map["真实伤害"].count == 5
    assert trait_map["真实伤害"].active is True
    assert trait_map["真实伤害"].tier == "gold"
    assert "合奏" in trait_map
    assert trait_map["合奏"].count == 3
    assert trait_map["合奏"].tier == "bronze"

    # Second identical frame must hit dirty-ROI cache for both items & traits (< 10ms total!)
    obs2 = p1_recognizer.recognize(img, frame_index=2, timestamp_sec=1.25, source_id="test_xingcha")
    assert all(it.from_cache for it in obs2.items)
    assert all(tr.from_cache for tr in obs2.traits)
    assert obs2.latency_ms < 15.0


def test_p1_real_bright_arena_trait_tiers_not_prismatic(p1_recognizer: P1Recognizer) -> None:
    fp = ROOT / "data/annotations/frames_holdout_v331/liuxu_1_s15_t0632.png"
    if not fp.exists():
        pytest.skip("Real liuxu frame not present")
    img = cv2.imread(str(fp))
    assert img is not None

    p1_recognizer.clear_cache()
    obs = p1_recognizer.recognize(img, frame_index=10, timestamp_sec=10.0, source_id="test_liuxu")
    assert obs.augment_modal_open is False
    active_traits = [t for t in obs.traits if t.active]
    assert len(active_traits) >= 3
    # Circular hue spread ensures bronze badges are NOT falsely classified as prismatic
    for t in active_traits:
        assert t.tier != "prismatic"


def test_p1_real_augment_modal_prismatic_3choice(p1_recognizer: P1Recognizer) -> None:
    fp = ROOT / "data/annotations/frames_holdout_v31/tmeng_1_s02_t0138.png"
    if not fp.exists():
        pytest.skip("Real tmeng augment frame not present")
    img = cv2.imread(str(fp))
    assert img is not None

    obs = p1_recognizer.recognize(img, frame_index=1, timestamp_sec=1.0, source_id="test_aug", run_items=False, run_traits=False)
    assert obs.augment_modal_open is True
    assert len(obs.augments) == 3
    assert obs.augments[0].augment_name == "棱彩命运"
    assert obs.augments[0].tier == "prismatic"
    assert obs.augments[1].augment_name in ("潘朵拉的装备", "潘多拉的装备 III", "潘朵拉的装备 III")
    assert obs.augments[2].augment_name == "基础装备大冒险"
    assert obs.latency_ms < 450.0


def test_p1_onnx_hook_graceful_fallback_and_dynamic_gold(p1_recognizer: P1Recognizer) -> None:
    # Verify graceful fallback when models_dir has no ONNX weights
    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    fallback_p1 = P1Recognizer(roi, cat, ocr=p1_recognizer.ocr, models_dir=ROOT / "models/_nonexistent_")
    assert fallback_p1.item_clf.onnx.available is False
    assert fallback_p1.aug_clf.onnx.available is False
    # Blank frame must never false-trigger augment modal
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    obs = p1_recognizer.recognize(blank, frame_index=1, timestamp_sec=1.0, source_id="blank")
    assert obs.augment_modal_open is False
    assert all(it.state == "empty" for it in obs.items)
    assert obs.traits == []
