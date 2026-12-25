"""Real-time background perception + causal tracking + tactical/strategic coaching engine.

Runs smoothly on both:
- Windows 11 live game (`WindowsCaptureSource`, pure-pixel read-only desktop grab)
- Local replay demo (`VideoSource`, loops or streams an MP4 for offline UI verification)

Features:
- Change-gated P0 & P1 Dirty-ROI caching (~150-250ms total end-to-end latency on CPU).
- Full causal P0 + P1 + P2 (3D ONNX + Trait Prior + Multi-Frame Voting + Combat Freeze + Opponent Scout).
- Dynamic Top-3 Set 19 Comp Routes + Positioning & Counter-Scout Text Tips + Key-Round Gemini Text Advisor.
- Thread-safe live state snapshots, one-click match reset, and manual user correction overrides.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional

from tft_livecoach.capture.frame_source import FrameSource, VideoSource, WindowsCaptureSource
from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.coach.strategic_advisor import StrategicTextAdvice, StrategicTextAdvisor
from tft_livecoach.coach.tactical_coach import TacticalAdvice, TacticalCoach
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import CausalStateSnapshot, FieldObservation, ObservationStatus
from tft_livecoach.state.board_tracker import CausalBoardTracker
from tft_livecoach.state.causal_tracker import CausalGameStateTracker
from tft_livecoach.vision.p0_recognizer import P0Recognizer
from tft_livecoach.vision.p1_recognizer import P1Observation, P1Recognizer
from tft_livecoach.vision.p2_recognizer import P2BoardObservation, P2BoardRecognizer


class LiveCoachEngine:
    """Thread-safe real-time TFT-LiveCoach loop feeding the standalone Companion Window."""

    def __init__(
        self,
        source: FrameSource,
        roi_profile: ROIProfile,
        catalog: TFTCatalog,
        *,
        target_hz: float = 2.5,
        ocr_threads: int = 2,
        loop_video: bool = True,
        p0_recognizer: Optional[P0Recognizer] = None,
        p1_recognizer: Optional[P1Recognizer] = None,
        p2_recognizer: Optional[P2BoardRecognizer] = None,
        coach: Optional[TacticalCoach] = None,
        strategic_advisor: Optional[StrategicTextAdvisor] = None,
    ) -> None:
        self.source = source
        self.roi_profile = roi_profile
        self.catalog = catalog
        self.target_hz = max(0.5, min(6.0, float(target_hz)))
        self.loop_video = loop_video

        self.p0 = p0_recognizer or P0Recognizer(
            roi_profile=roi_profile,
            catalog=catalog,
            ocr_threads=ocr_threads,
            enable_dirty_roi_cache=True,
        )
        self.p1 = p1_recognizer or P1Recognizer(
            roi_profile=roi_profile,
            catalog=catalog,
            ocr=self.p0.ocr,
            enable_dirty_roi_cache=True,
        )
        self.p2 = p2_recognizer or P2BoardRecognizer(
            roi_profile=roi_profile,
            catalog=catalog,
            p1_recognizer=self.p1,
            ocr=self.p0.ocr,
            ocr_threads=ocr_threads,
        )
        self.p0_tracker = CausalGameStateTracker()
        self.board_tracker = CausalBoardTracker(catalog=catalog)
        self.coach = coach or TacticalCoach(ddragon_dir=catalog.ddragon_dir)
        self.strategic_advisor = strategic_advisor or StrategicTextAdvisor()

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_p0: Optional[CausalStateSnapshot] = None
        self._latest_p1: Optional[P1Observation] = None
        self._latest_p2: Optional[P2BoardObservation] = None
        self._latest_advice: Optional[TacticalAdvice] = None
        self._latest_strategic: Optional[StrategicTextAdvice] = None
        self._manual_overrides: dict[str, Any] = {}

        self._running: bool = False
        self._paused: bool = False
        self._ticks: int = 0
        self._last_error: str = ""
        self._last_tick_ms: float = 0.0
        self._last_update_wall: float = 0.0
        self._video_cursor_sec: float = 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="tft-livecoach-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.source.close()

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    def reset_match(self) -> None:
        with self._lock:
            self.p0.reset_tracking()
            self.p0_tracker.reset()
            self.board_tracker.reset()
            self.strategic_advisor.reset_match()
            self._manual_overrides.clear()
            self._latest_p0 = None
            self._latest_p1 = None
            self._latest_p2 = None
            self._latest_advice = None
            self._latest_strategic = None
            self._ticks = 0
            self._video_cursor_sec = 0.0

    def set_manual_override(self, field: str, value: Any) -> dict[str, Any]:
        """Allow player to manually correct an OCR field (gold/level/hp/stage) until cleared."""
        with self._lock:
            if value is None or value == "":
                self._manual_overrides.pop(field, None)
            elif field in ("gold", "level", "hp"):
                self._manual_overrides[field] = int(value)
            elif field == "stage":
                self._manual_overrides[field] = str(value).strip()
            return dict(self._manual_overrides)

    def _apply_overrides(self, snap: CausalStateSnapshot) -> CausalStateSnapshot:
        if not self._manual_overrides:
            return snap
        updates: dict[str, Any] = {}
        for k, v in self._manual_overrides.items():
            if k in ("stage", "gold", "level", "hp"):
                updates[k] = FieldObservation(
                    value=v,
                    status=ObservationStatus.OBSERVED,
                    confidence=1.0,
                    raw_text=str(v),
                    reason="manual_user_override",
                )
        return snap.model_copy(update=updates) if updates else snap

    def step_once(self) -> Optional[dict[str, Any]]:
        """Process a single live frame end-to-end and update cached snapshot (also callable in tests)."""
        t0 = time.perf_counter()
        if isinstance(self.source, VideoSource):
            step = 1.0 / self.target_hz
            pkt = self.source.seek_time(self._video_cursor_sec)
            self._video_cursor_sec += step
            if pkt is None or self._video_cursor_sec >= self.source.duration_sec:
                if self.loop_video:
                    self._video_cursor_sec = 0.0
                    with self._lock:
                        self.p0_tracker.reset()
                        self.board_tracker.reset()
                        self.strategic_advisor.reset_match()
                    pkt = self.source.seek(0)
                else:
                    return None
        else:
            pkt = self.source.read_next()
            if pkt is None:
                return None

        raw_p0 = self.p0.recognize(
            pkt.image_bgr,
            frame_index=pkt.frame_index,
            timestamp_sec=pkt.timestamp_sec,
            source_id=pkt.source_id,
        )
        raw_p1 = self.p1.recognize(
            pkt.image_bgr,
            frame_index=pkt.frame_index,
            timestamp_sec=pkt.timestamp_sec,
            source_id=pkt.source_id,
        )
        active_traits = {
            t.trait_name.strip()
            for t in raw_p1.traits
            if t.status != ObservationStatus.UNKNOWN and t.trait_name
        }
        raw_p2 = self.p2.recognize(
            pkt.image_bgr,
            frame_index=pkt.frame_index,
            timestamp_sec=pkt.timestamp_sec,
            source_id=pkt.source_id,
            augment_modal_open=raw_p1.augment_modal_open,
            extract_appearance=True,
            active_traits=active_traits,
        )

        with self._lock:
            p0_snap = self._apply_overrides(self.p0_tracker.update(raw_p0))
            p2_tracked = self.board_tracker.update(raw_p2, p0_snap=p0_snap, p1_obs=raw_p1)
            advice = self.coach.advise(p0_snap, raw_p1, p2_tracked)

            if advice.is_key_round and self.strategic_advisor.should_auto_trigger(advice.stage):
                self._latest_strategic = self.strategic_advisor.advise(
                    advice, p1=raw_p1, p2=p2_tracked, manual=False
                )

            self._latest_p0 = p0_snap
            self._latest_p1 = raw_p1
            self._latest_p2 = p2_tracked
            self._latest_advice = advice
            self._ticks += 1
            self._last_tick_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_update_wall = time.time()
            self._last_error = ""

        return self.get_snapshot()

    def trigger_strategic(self, force_local: bool = False) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._latest_advice is None:
                return None
            st = self.strategic_advisor.advise(
                self._latest_advice,
                p1=self._latest_p1,
                p2=self._latest_p2,
                manual=True,
                force_local=force_local,
            )
            self._latest_strategic = st
            return st.model_dump()

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            win_found = (
                self.source.window_found if isinstance(self.source, WindowsCaptureSource) else True
            )
            win_rect = (
                self.source.last_window_rect if isinstance(self.source, WindowsCaptureSource) else None
            )
            return {
                "status": {
                    "running": self._running,
                    "paused": self._paused,
                    "source_id": self.source.source_id,
                    "is_windows_live": isinstance(self.source, WindowsCaptureSource),
                    "window_found": win_found,
                    "window_rect": win_rect,
                    "ticks": self._ticks,
                    "total_ms": self._last_tick_ms,
                    "p0_ms": self._latest_p0.raw_observation.latency_ms if (self._latest_p0 and self._latest_p0.raw_observation) else 0.0,
                    "p1_ms": self._latest_p1.latency_ms if self._latest_p1 else 0.0,
                    "p2_ms": self._latest_p2.latency_ms if self._latest_p2 else 0.0,
                    "coach_ms": self._latest_advice.latency_ms if self._latest_advice else 0.0,
                    "updated_at": self._last_update_wall,
                    "overrides": dict(self._manual_overrides),
                    "error": self._last_error,
                },
                "p0": self._latest_p0.model_dump(exclude={"raw_observation"}) if self._latest_p0 else None,
                "p1": self._latest_p1.model_dump() if self._latest_p1 else None,
                "p2": self._latest_p2.model_dump() if self._latest_p2 else None,
                "advice": self._latest_advice.model_dump() if self._latest_advice else None,
                "strategic": self._latest_strategic.model_dump() if self._latest_strategic else None,
            }

    def _run_loop(self) -> None:
        interval = 1.0 / self.target_hz
        while not self._stop_evt.is_set():
            if self._paused:
                time.sleep(0.15)
                continue
            t0 = time.monotonic()
            try:
                self.step_once()
            except Exception as exc:
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
            rem = interval - (time.monotonic() - t0)
            if rem > 0:
                self._stop_evt.wait(timeout=rem)
