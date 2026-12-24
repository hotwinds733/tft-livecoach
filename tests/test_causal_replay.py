"""Strict causality & real-time pacing verification tests (Task 4)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from tft_livecoach.capture.frame_source import VideoSource
from tft_livecoach.core.schemas import (
    FieldObservation,
    ObservationStatus,
    P0Observation,
    ShopSlotObservation,
    ShopSlotState,
)
from tft_livecoach.state.causal_tracker import CausalGameStateTracker


def _obs(idx: int, ts: float, stage: str, gold: int, level: int, hp: int, champs: list[str]) -> P0Observation:
    slots = []
    for i, c in enumerate(champs):
        if c == "EMPTY":
            slots.append(ShopSlotObservation(slot_index=i, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED, confidence=0.95))
        elif c == "UNKNOWN":
            slots.append(ShopSlotObservation(slot_index=i, state=ShopSlotState.UNKNOWN, status=ObservationStatus.UNKNOWN, confidence=0.0))
        else:
            slots.append(ShopSlotObservation(slot_index=i, state=ShopSlotState.CHAMPION, status=ObservationStatus.OBSERVED, champion_name=c, confidence=0.95))
    return P0Observation(
        frame_index=idx,
        timestamp_sec=ts,
        scene_valid=True,
        stage=FieldObservation(value=stage, status=ObservationStatus.OBSERVED, confidence=0.95),
        gold=FieldObservation(value=gold, status=ObservationStatus.OBSERVED, confidence=0.95),
        level=FieldObservation(value=level, status=ObservationStatus.OBSERVED, confidence=0.95),
        hp=FieldObservation(value=hp, status=ObservationStatus.OBSERVED, confidence=0.95),
        shop=slots,
    )


def test_causal_prefix_invariance():
    """Verify state at frame k is 100% invariant to any future frames > k (zero lookahead)."""
    prefix = [
        _obs(0, 0.0, "2-1", 10, 4, 100, ["安妮", "佐伊", "莉莉娅", "凯南", "瑟提"]),
        _obs(1, 2.0, "2-1", 8, 4, 100, ["EMPTY", "佐伊", "莉莉娅", "凯南", "瑟提"]),
        _obs(2, 4.0, "2-2", 14, 4, 96, ["艾克", "奥拉夫", "布隆", "纳尔", "拉克丝"]),
    ]
    future_a = [_obs(3, 6.0, "2-3", 20, 5, 96, ["EMPTY"] * 5)]
    future_b = [_obs(3, 6.0, "6-5", 0, 10, 1, ["厄斐琉斯"] * 5)]

    t_a = CausalGameStateTracker()
    snaps_a = [t_a.update(o) for o in (prefix + future_a)]

    t_b = CausalGameStateTracker()
    snaps_b = [t_b.update(o) for o in (prefix + future_b)]

    for k in range(len(prefix)):
        assert snaps_a[k].model_dump() == snaps_b[k].model_dump()

    # Check causal inferred actions: buy on frame 1, stage_advance + refresh + hp_change on frame 2
    a1_types = {a.action_type for a in snaps_a[1].inferred_actions}
    assert "buy" in a1_types
    assert "gold_change" in a1_types
    a2_types = {a.action_type for a in snaps_a[2].inferred_actions}
    assert {"stage_advance", "refresh", "hp_change"}.issubset(a2_types)


def test_video_source_realtime_pacing(tmp_path: Path):
    mp4 = tmp_path / "pace.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for _ in range(6):
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()

    t0 = time.perf_counter()
    with VideoSource(mp4) as src:
        pkts = list(src.iter_frames(step_sec=0.2, start_sec=0.0, end_sec=0.4, realtime_pace=True))
    elapsed = time.perf_counter() - t0
    assert len(pkts) == 3
    assert elapsed >= 0.35


def test_causal_hp_large_drop_vs_transient_glitch():
    """Verify real combat damage (-20 immediately, -35 in 2 frames without backfilling) and 47->7 glitch suppression."""
    tracker = CausalGameStateTracker(confirm_frames=2)

    # 1. Establish 47 HP
    s0 = tracker.update(_obs(0, 0.0, "5-1", 20, 8, 47, ["EMPTY"] * 5))
    assert s0.hp.value == 47 and s0.hp.status == ObservationStatus.OBSERVED

    # 2. Transient single-frame misread 47 -> 7 -> 47 must NOT emit 7
    s1 = tracker.update(_obs(1, 0.5, "5-1", 20, 8, 7, ["EMPTY"] * 5))
    assert s1.hp.value == 47 and s1.hp.status == ObservationStatus.INFERRED
    s2 = tracker.update(_obs(2, 1.0, "5-1", 20, 8, 47, ["EMPTY"] * 5))
    assert s2.hp.value == 47 and s2.hp.status == ObservationStatus.OBSERVED

    # 3. Real normal combat loss (-16 HP: 47 -> 31) confirms immediately on frame 1
    s3 = tracker.update(_obs(3, 5.0, "5-2", 25, 8, 31, ["EMPTY"] * 5))
    assert s3.hp.value == 31 and s3.hp.status == ObservationStatus.OBSERVED

    # 4. Real extreme late-game loss (-30 HP: 31 -> 1) requires 2 consecutive frames & never backfills s4
    s4 = tracker.update(_obs(4, 10.0, "5-3", 25, 8, 1, ["EMPTY"] * 5))
    assert s4.hp.value == 31 and s4.hp.status == ObservationStatus.INFERRED
    s5 = tracker.update(_obs(5, 10.3, "5-3", 25, 8, 1, ["EMPTY"] * 5))
    assert s5.hp.value == 1 and s5.hp.status == ObservationStatus.OBSERVED
    # Verify NO backfilling of s4
    assert tracker.history[4].hp.value == 31


def test_dirty_roi_cache_hit_and_invalidation():
    """Verify v3.1 Dirty-ROI cache speeds up unchanged frames and immediately invalidates on ROI pixel changes."""
    from pathlib import Path
    from tft_livecoach.capture.roi import ROIProfile
    from tft_livecoach.core.catalog import TFTCatalog
    from tft_livecoach.vision.p0_recognizer import P0Recognizer

    root = Path(__file__).resolve().parents[1]
    sample_img = root / "data/annotations/frames_holdout_v3/shoutuge_1_s01_t0042.png"
    if not sample_img.exists():
        return
    frame = cv2.imread(str(sample_img))
    assert frame is not None
    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(root / "data/static/ddragon")
    rec = P0Recognizer(roi_profile=roi, catalog=cat, enable_avatar_lock=True, enable_dirty_roi_cache=True)

    # First pass populates cache
    o1 = rec.recognize(frame, frame_index=0, timestamp_sec=0.0, source_id="cache_test")
    assert o1.hp.value == 71 and o1.gold.value == 56 and o1.level.value == 6

    # Second identical frame hits cache on all observed ROIs (very fast)
    o2 = rec.recognize(frame, frame_index=1, timestamp_sec=0.25, source_id="cache_test")
    assert o2.hp.value == 71 and o2.gold.value == 56 and o2.level.value == 6
    assert o2.latency_ms < o1.latency_ms * 0.35

    # Perturb gold ROI -> must invalidate gold cache immediately
    frame_mod = frame.copy()
    box = roi.to_pixel_box("gold", frame.shape[1], frame.shape[0])
    frame_mod[box.y1 : box.y2, box.x1 : box.x2] = 0
    o3 = rec.recognize(frame_mod, frame_index=2, timestamp_sec=0.5, source_id="cache_test")
    assert o3.gold.status == ObservationStatus.UNKNOWN
    # And UNKNOWN must NOT be cached: restoring original frame immediately recovers gold=56
    o4 = rec.recognize(frame, frame_index=3, timestamp_sec=0.75, source_id="cache_test")
    assert o4.gold.value == 56 and o4.gold.status == ObservationStatus.OBSERVED


def test_cached_replay_cannot_confirm_hp_or_gold_glitch():
    """Reproduce Red-Team tmeng t=1969.33s bug: from_cache=True must NEVER supply a 2nd confirmation vote."""
    tracker = CausalGameStateTracker(confirm_frames=2)

    # Establish stable HP=64, Gold=68
    s0 = tracker.update(_obs(0, 0.0, "5-7", 68, 9, 64, ["拉克丝"] * 5))
    assert s0.hp.value == 64 and s0.gold.value == 68

    # Frame 1: fresh transient misread HP=1 (-63 drop) and Gold=1 (-67 drop with UNKNOWN shop)
    bad_f1 = _obs(1, 0.25, "5-7", 1, 9, 1, ["UNKNOWN"] * 5)
    s1 = tracker.update(bad_f1)
    assert s1.hp.value == 64 and s1.hp.status == ObservationStatus.INFERRED
    assert s1.gold.value == 68 and s1.gold.status == ObservationStatus.INFERRED
    assert not any(a.action_type in ("hp_change", "gold_change") for a in s1.inferred_actions)

    # Frame 2 & Frame 3: cached replays (from_cache=True) of HP=1 and Gold=1 MUST NOT confirm!
    bad_cached = bad_f1.model_copy(
        update={
            "frame_index": 2,
            "timestamp_sec": 0.50,
            "hp": bad_f1.hp.model_copy(update={"from_cache": True}),
            "gold": bad_f1.gold.model_copy(update={"from_cache": True}),
        }
    )
    s2 = tracker.update(bad_cached)
    assert s2.hp.value == 64 and s2.hp.status == ObservationStatus.INFERRED
    assert s2.gold.value == 68 and s2.gold.status == ObservationStatus.INFERRED
    assert not any(a.action_type in ("hp_change", "gold_change") for a in s2.inferred_actions)

    # Frame 3: independent fresh confirmation (from_cache=False) DOES confirm genuine drop
    bad_f3 = _obs(3, 0.75, "5-7", 1, 9, 1, ["UNKNOWN"] * 5)
    s3 = tracker.update(bad_f3)
    assert s3.hp.value == 1 and s3.hp.status == ObservationStatus.OBSERVED
    assert s3.gold.value == 1 and s3.gold.status == ObservationStatus.OBSERVED


def test_dirty_roi_cache_clears_on_invalid_scene_and_backward_frame():
    """Verify Dirty-ROI cache clears on blank frames (not scene_valid) and backward frame_index with empty source_id."""
    from pathlib import Path
    from tft_livecoach.capture.roi import ROIProfile
    from tft_livecoach.core.catalog import TFTCatalog
    from tft_livecoach.vision.p0_recognizer import P0Recognizer

    root = Path(__file__).resolve().parents[1]
    sample_img = root / "data/annotations/frames_holdout_v3/shoutuge_1_s01_t0042.png"
    if not sample_img.exists():
        return
    frame = cv2.imread(str(sample_img))
    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(root / "data/static/ddragon")
    rec = P0Recognizer(roi_profile=roi, catalog=cat, enable_avatar_lock=True, enable_dirty_roi_cache=True)

    o1 = rec.recognize(frame, frame_index=10, timestamp_sec=1.0, source_id="")
    assert o1.hp.from_cache is False
    o2 = rec.recognize(frame, frame_index=11, timestamp_sec=1.25, source_id="")
    assert o2.hp.from_cache is True

    # Blank frame clears cache
    black = np.zeros_like(frame)
    ob = rec.recognize(black, frame_index=12, timestamp_sec=1.5, source_id="")
    assert ob.scene_valid is False
    o3 = rec.recognize(frame, frame_index=13, timestamp_sec=1.75, source_id="")
    assert o3.hp.from_cache is False

    # Backward or repeated frame_index with empty source_id also clears cache
    o4 = rec.recognize(frame, frame_index=0, timestamp_sec=0.0, source_id="")
    assert o4.hp.from_cache is False
    o5 = rec.recognize(frame, frame_index=0, timestamp_sec=0.0, source_id="")
    assert o5.hp.from_cache is False


def test_tracker_reset_clears_gold_buf_and_event_scorer_no_cascade():
    """Verify CausalGameStateTracker.reset() clears _gold_buf and score_realtime_events avoids domino cascades."""
    from tft_livecoach.eval.realtime_bench import score_realtime_events

    tracker = CausalGameStateTracker(confirm_frames=2)
    tracker.update(_obs(0, 0.0, "5-7", 68, 9, 64, ["阿木木"] * 5))
    tracker.update(_obs(1, 0.25, "5-7", 1, 9, 64, ["UNKNOWN"] * 5))
    assert len(tracker._gold_buf) == 2
    tracker.reset()
    assert len(tracker._gold_buf) == 0

    # Missed buy at t=10.0 should NOT cause buy at t=11.0 (slot 2) to mismatch or cascade
    gt = [
        {"action_type": "buy", "onset_sec": 10.0, "details": "slot1:俄洛伊"},
        {"action_type": "buy", "onset_sec": 11.0, "details": "slot2:奎桑提"},
    ]
    det = [
        {"action_type": "buy", "video_ts": 11.15, "details": {"slot": 2}, "state_ready_ms": 120.0},
    ]
    sc = score_realtime_events(gt, det)
    assert sc["buy"]["detected_matched"] == 1
    assert sc["buy"]["missed_count"] == 1
    assert sc["buy"]["false_positive_count"] == 0
    assert sc["buy"]["delay_p50_ms"] == 270.0


