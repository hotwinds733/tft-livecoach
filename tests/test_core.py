"""Unit tests for FrameSource, ROIProfile, Catalog, CausalGameStateTracker, and leakage guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tft_livecoach.capture.frame_source import ImageSource, WindowsCaptureSource
from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.schemas import (
    FieldObservation,
    ObservationStatus,
    P0Observation,
    ROIRect,
    ShopSlotObservation,
    ShopSlotState,
)
from tft_livecoach.eval.evaluator import validate_no_split_leakage
from tft_livecoach.state.causal_tracker import CausalGameStateTracker


def test_roi_virtual_viewport_16x9_and_non_16x9():
    assert ROIProfile.compute_virtual_16x9_viewport(1920, 1080) == (0, 0, 1920, 1080)
    assert ROIProfile.compute_virtual_16x9_viewport(1280, 720) == (0, 0, 1280, 720)
    # 16:10 letterboxed
    vx, vy, vw, vh = ROIProfile.compute_virtual_16x9_viewport(2560, 1600)
    assert vx == 0 and vw == 2560 and vh == 1440 and vy == 80
    # 21:9 pillarboxed
    vx, vy, vw, vh = ROIProfile.compute_virtual_16x9_viewport(2560, 1080)
    assert vy == 0 and vh == 1080 and vw == 1920 and vx == 320


def test_roi_crop_and_overlay():
    profile = ROIProfile(
        name="test",
        regions={
            "stage": ROIRect(x=0.4, y=0.01, w=0.05, h=0.03, group="p0_hud"),
            "gold": ROIRect(x=0.45, y=0.81, w=0.05, h=0.04, group="p0_hud"),
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop = profile.crop(frame, "stage")
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    overlay = profile.draw_overlay(frame)
    assert overlay.shape == frame.shape


def test_windows_capture_guard_and_injected_grab():
    import sys

    src = WindowsCaptureSource()
    if sys.platform != "win32":
        with pytest.raises(RuntimeError, match="Windows 11"):
            src.read_next()

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    mock_src = WindowsCaptureSource(grab_fn=lambda: frame)
    pkt = mock_src.read_next()
    assert pkt is not None
    assert pkt.width == 1280 and pkt.height == 720
    assert pkt.frame_index == 0
    assert mock_src.window_found is True


def test_causal_tracker_monotonicity_and_unknown():
    tracker = CausalGameStateTracker(confirm_frames=2)

    def make_obs(ts: float, stage: str | None, gold: int | None, valid: bool = True) -> P0Observation:
        return P0Observation(
            frame_index=int(ts),
            timestamp_sec=ts,
            scene_valid=valid,
            stage=FieldObservation(
                value=stage,
                status=ObservationStatus.OBSERVED if stage else ObservationStatus.UNKNOWN,
                confidence=0.95 if stage else 0.0,
            ),
            gold=FieldObservation(
                value=gold,
                status=ObservationStatus.OBSERVED if gold is not None else ObservationStatus.UNKNOWN,
                confidence=0.95 if gold is not None else 0.0,
            ),
            shop=[
                ShopSlotObservation(slot_index=i, state=ShopSlotState.EMPTY_OR_BOUGHT, status=ObservationStatus.OBSERVED)
                for i in range(5)
            ],
        )

    s1 = tracker.update(make_obs(1.0, "2-1", 10))
    assert s1.stage.value == "2-1" and s1.stage.status == ObservationStatus.OBSERVED

    # Invalid scene must output UNKNOWN rather than hallucinating
    s2 = tracker.update(make_obs(2.0, None, None, valid=False))
    assert s2.scene_valid is False
    assert s2.stage.status == ObservationStatus.UNKNOWN
    assert s2.gold.status == ObservationStatus.UNKNOWN

    # Non-monotonic timestamp violates causality and must raise
    with pytest.raises(ValueError, match="Causality violation"):
        tracker.update(make_obs(1.5, "2-2", 12))


def test_eval_split_leakage_guard():
    good = [
        {"split": "dev", "video_id": "v1", "author": "a1"},
        {"split": "test", "video_id": "v2", "author": "a2"},
    ]
    validate_no_split_leakage(good)

    bad_video = [
        {"split": "dev", "video_id": "v1", "author": "a1"},
        {"split": "test", "video_id": "v1", "author": "a2"},
    ]
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        validate_no_split_leakage(bad_video)

    bad_author = [
        {"split": "dev", "video_id": "v1", "author": "same_author"},
        {"split": "test", "video_id": "v2", "author": "same_author"},
    ]
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        validate_no_split_leakage(bad_author)
