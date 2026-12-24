"""Phase 1.1 P0 Visual Recognizer (v3): Stage, Gold, Level, HP, and 5 Shop Champion Slots.

Upgrades over preserved v2.3 (`p0_recognizer_v23.py`):
- Replaces fragile continuous HSV gold-pixel HP scanning with:
  1. Damage Meter mode detection (locks pinned top-right row 0 immediately, eliminating
     damage-bar misreads like shendu s23 `1,275 -> 27`).
  2. Discrete 8-row structural geometry (`r0..r7` at `cy_norm = 0.190 + k * 0.0735`):
     - Enlarged 1.35x avatar outer-arc protrusion (`|dy| = 0.026..0.033*vh`, immune to
       yellow/gold opponent Little Legend hair & carousel beams, and disambiguates identical avatars).
     - Enlarged HP pill top/bottom horizontal gold rim contrast (`rim_gold - interior_gold`).
     - Left diamond pill-tip rim + dark pill interior check.
  3. Optional bounded cross-frame Local Player Tactician Avatar Lock (`enable_avatar_lock`)
     with automatic mid-video lock and automatic re-localization on camera switch / scene cut.
- Preserves zero-DBNet rec-only fast path for deterministic sub-350ms CPU P95 latency.
"""

from __future__ import annotations

import re
import time
from typing import Optional

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import ChampionEntry, TFTCatalog
from tft_livecoach.core.schemas import (
    FieldObservation,
    ObservationStatus,
    P0Observation,
    ShopSlotObservation,
    ShopSlotState,
)


class _VisualArtMatcher:
    """Lightweight normalized LAB descriptor matcher over Data Dragon Set splash art."""

    def __init__(self, catalog: TFTCatalog) -> None:
        self.entries: list[ChampionEntry] = []
        self.feats: Optional[np.ndarray] = None
        self._build_index(catalog)

    @staticmethod
    def _extract_feature(img_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_bgr, (40, 24), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 0] = (lab[:, :, 0] - lab[:, :, 0].mean()) / (lab[:, :, 0].std() + 1e-5)
        lab[:, :, 1] = (lab[:, :, 1] - 128.0) / 32.0
        lab[:, :, 2] = (lab[:, :, 2] - 128.0) / 32.0
        vec = lab.reshape(-1)
        norm = np.linalg.norm(vec) + 1e-6
        return vec / norm

    def _build_index(self, catalog: TFTCatalog) -> None:
        vectors: list[np.ndarray] = []
        entries: list[ChampionEntry] = []
        for entry in catalog.champions.values():
            if not entry.icon_path or not entry.icon_path.exists():
                continue
            img = cv2.imread(str(entry.icon_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            crop = img[int(h * 0.05) : int(h * 0.78), int(w * 0.05) : int(w * 0.95)]
            vectors.append(self._extract_feature(crop))
            entries.append(entry)
        self.entries = entries
        if vectors:
            self.feats = np.stack(vectors, axis=0)

    def match(
        self,
        art_bgr: np.ndarray,
        cost_hint: Optional[int] = None,
    ) -> tuple[Optional[ChampionEntry], float]:
        if self.feats is None or art_bgr.size == 0:
            return None, 0.0
        q = self._extract_feature(art_bgr)
        sims = self.feats @ q
        if cost_hint is not None:
            bonus = np.array(
                [0.05 if e.tier == cost_hint else -0.05 for e in self.entries], dtype=np.float32
            )
            adj = sims + bonus
        else:
            adj = sims
        idx = int(np.argmax(adj))
        score = float(np.clip((sims[idx] + 1.0) * 0.5, 0.0, 1.0))
        return self.entries[idx], round(score, 4)


class P0Recognizer:
    """Pure-vision P0 recognizer v3.1 for TFT PC Set 19 16:9 frames."""

    # Fixed normalized y-centers of the 8 right-scoreboard slots in Set 19 16:9 HUD
    SCOREBOARD_ROW0_Y = 0.190
    SCOREBOARD_ROW_STEP = 0.0735

    def __init__(
        self,
        roi_profile: ROIProfile,
        catalog: TFTCatalog,
        ocr_threads: int = 2,
        enable_avatar_lock: bool = True,
        enable_dirty_roi_cache: bool = False,
        dirty_refresh_interval: int = 16,
    ) -> None:
        self.roi_profile = roi_profile
        self.catalog = catalog
        self.enable_avatar_lock = enable_avatar_lock
        self.enable_dirty_roi_cache = enable_dirty_roi_cache
        self.dirty_refresh_interval = max(1, dirty_refresh_interval)
        self.ocr = RapidOCR(
            intra_op_num_threads=ocr_threads,
            inter_op_num_threads=1,
        )
        self.art_matcher = _VisualArtMatcher(catalog)
        self._locked_avatar_feat: Optional[np.ndarray] = None
        self._locked_source_id: str = ""
        self._last_hp_row: Optional[int] = None
        # Optional causal Dirty-ROI cache (only used when enable_dirty_roi_cache=True)
        self._cache_source_id: str = ""
        self._cache_step: int = 0
        self._roi_thumbs: dict[str, np.ndarray] = {}
        self._roi_obs: dict[str, object] = {}
        self._roi_step: dict[str, int] = {}

    def reset_tracking(self) -> None:
        """Reset cross-frame Tactician avatar lock and Dirty-ROI cache."""
        self._locked_avatar_feat = None
        self._locked_source_id = ""
        self._last_hp_row = None
        self._cache_source_id = ""
        self._cache_step = 0
        self._roi_thumbs.clear()
        self._roi_obs.clear()
        self._roi_step.clear()

    @staticmethod
    def _roi_thumb(crop_bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros((size[1], size[0]), dtype=np.uint8)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    def _try_dirty_cache(
        self,
        key: str,
        thumb: np.ndarray,
        mad_thresh: float,
        p95_thresh: float,
        max_thresh: float = 255.0,
    ) -> Optional[object]:
        if not self.enable_dirty_roi_cache:
            return None
        prev_thumb = self._roi_thumbs.get(key)
        prev_obs = self._roi_obs.get(key)
        prev_step = self._roi_step.get(key, -9999)
        if prev_thumb is None or prev_obs is None:
            return None
        if (self._cache_step - prev_step) >= self.dirty_refresh_interval:
            return None
        if prev_thumb.shape != thumb.shape:
            return None
        diff = np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))
        if (
            float(np.mean(diff)) < mad_thresh
            and float(np.percentile(diff, 95)) < p95_thresh
            and float(np.max(diff)) < max_thresh
        ):
            return prev_obs
        return None

    def _store_dirty_cache(self, key: str, thumb: np.ndarray, obs: object, cacheable: bool) -> None:
        if not self.enable_dirty_roi_cache:
            return
        if cacheable:
            self._roi_thumbs[key] = thumb
            self._roi_obs[key] = obs
            self._roi_step[key] = self._cache_step
        else:
            # Never cache UNKNOWN/rejected observations; force fresh OCR next frame
            self._roi_thumbs.pop(key, None)
            self._roi_obs.pop(key, None)
            self._roi_step.pop(key, None)

    # ---------- Fast Rec-Only OCR Helpers ----------

    @staticmethod
    def _resize_for_rec(crop_bgr: np.ndarray, target_h: int = 44) -> np.ndarray:
        h, w = crop_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return crop_bgr
        scale = target_h / float(h)
        new_w = max(8, min(280, int(round(w * scale))))
        return cv2.resize(crop_bgr, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

    def _ocr_rec_fast(self, crop_bgr: np.ndarray, target_h: int = 44, pad: int = 3) -> tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return "", 0.0
        img = self._resize_for_rec(crop_bgr, target_h=target_h)
        if pad > 0:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        res, _ = self.ocr(img, use_det=False, use_cls=False, use_rec=True)
        if res:
            first = res[0]
            if isinstance(first, (list, tuple)) and len(first) >= 2:
                return str(first[0]).strip(), float(first[1])
        return "", 0.0

    @staticmethod
    def _enhance_bright_text(crop_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        v_eq = clahe.apply(v)
        return cv2.cvtColor(v_eq, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _binarize_white_digits(crop_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 2] >= 125) & (hsv[:, :, 1] <= 95)
        out = np.zeros_like(crop_bgr)
        out[mask] = (255, 255, 255)
        return out

    @staticmethod
    def _mask_gold_coin(crop_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        coin_mask = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 85)
        out = crop_bgr.copy()
        out[coin_mask] = (14, 18, 24)
        return out

    @staticmethod
    def _stretch_contrast(crop_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

    # ---------- Scene & Decoupled HUD Visibility Gates (< 2ms) ----------

    @staticmethod
    def _check_scene_valid(frame_bgr: np.ndarray) -> tuple[bool, str]:
        mean_luma = float(np.mean(frame_bgr))
        std_luma = float(np.std(frame_bgr))
        if mean_luma < 10.0 or std_luma < 8.0:
            return False, "blank_or_black_frame"
        return True, ""

    def _detect_bottom_hud_state(self, frame_bgr: np.ndarray) -> tuple[bool, bool, bool]:
        """Color-invariant HUD gate returning (level_bar_visible, gold_visible, shop_cards_visible)."""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)

        lvl_bar = frame_bgr[
            int(vy + 0.812 * vh) : int(vy + 0.848 * vh),
            int(vx + 0.142 * vw) : int(vx + 0.440 * vw),
        ]
        top_border = frame_bgr[
            int(vy + 0.807 * vh) : int(vy + 0.816 * vh),
            int(vx + 0.142 * vw) : int(vx + 0.440 * vw),
        ]
        left_btns = frame_bgr[
            int(vy + 0.860 * vh) : int(vy + 0.990 * vh),
            int(vx + 0.145 * vw) : int(vx + 0.242 * vw),
        ]
        gold_pill = frame_bgr[
            int(vy + 0.812 * vh) : int(vy + 0.848 * vh),
            int(vx + 0.465 * vw) : int(vx + 0.530 * vw),
        ]
        if lvl_bar.size == 0 or top_border.size == 0 or left_btns.size == 0 or gold_pill.size == 0:
            return False, False, False

        lvl_gray = cv2.cvtColor(lvl_bar, cv2.COLOR_BGR2GRAY)
        bar_mean = float(np.mean(lvl_gray))
        bar_dark_frac = float(np.mean(lvl_gray < 65))
        top_gray = cv2.cvtColor(top_border, cv2.COLOR_BGR2GRAY).astype(np.float32)
        horiz_edge = float(np.mean(np.max(top_gray, axis=0) - np.min(top_gray, axis=0)))

        bar_p98 = float(np.percentile(lvl_gray, 98))
        level_bar_visible = (bar_mean < 68.0) and (bar_dark_frac > 0.60) and (bar_p98 > 75.0) and (horiz_edge > 12.0)

        if not level_bar_visible:
            return False, False, False

        gold_gray = cv2.cvtColor(gold_pill, cv2.COLOR_BGR2GRAY)
        gold_dark_frac = float(np.mean(gold_gray < 75))
        gold_visible = gold_dark_frac > 0.50

        btn_gray = cv2.cvtColor(left_btns, cv2.COLOR_BGR2GRAY)
        btn_edges = cv2.Canny(btn_gray, 35, 100)
        btn_edge_density = float(np.mean(btn_edges > 0))
        bh = btn_gray.shape[0]
        top_half_std = float(np.std(btn_gray[: bh // 2, :]))
        bot_half_std = float(np.std(btn_gray[bh // 2 :, :]))
        has_left_buttons = (btn_edge_density >= 0.045) and (top_half_std >= 12.0) and (bot_half_std >= 12.0)

        shop_cards_visible = bool(has_left_buttons and gold_visible)
        return level_bar_visible, gold_visible, shop_cards_visible

    # ---------- P0 Field Recognizers ----------

    def _recognize_stage(self, frame_bgr: np.ndarray) -> FieldObservation[str]:
        crop = self.roi_profile.crop(frame_bgr, "stage")
        raw_texts: list[str] = []

        for variant in (crop, self._enhance_bright_text(crop)):
            txt, conf = self._ocr_rec_fast(variant, target_h=44)
            if txt:
                raw_texts.append(txt)
            norm = txt.replace("—", "-").replace("–", "-").replace("_", "-").replace(" ", "")
            m = re.search(r"([1-8])[-.,:]([1-7])", norm)
            if m and conf >= 0.60:
                return FieldObservation(
                    value=f"{m.group(1)}-{m.group(2)}",
                    status=ObservationStatus.OBSERVED,
                    confidence=round(conf, 4),
                    raw_text=" | ".join(raw_texts),
                )

        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)
        for x1f, x2f in ((0.380, 0.438), (0.418, 0.466)):
            alt = frame_bgr[
                int(vy + 0.002 * vh) : int(vy + 0.036 * vh),
                int(vx + x1f * vw) : int(vx + x2f * vw),
            ]
            txt, conf = self._ocr_rec_fast(self._enhance_bright_text(alt), target_h=44)
            if txt:
                raw_texts.append(txt)
            norm = txt.replace("—", "-").replace("–", "-").replace("_", "-").replace(" ", "")
            m = re.search(r"([1-8])[-.,:]([1-7])", norm)
            if m and conf >= 0.62:
                return FieldObservation(
                    value=f"{m.group(1)}-{m.group(2)}",
                    status=ObservationStatus.OBSERVED,
                    confidence=round(conf, 4),
                    raw_text=" | ".join(raw_texts),
                )

        return FieldObservation(
            value=None,
            status=ObservationStatus.UNKNOWN,
            confidence=0.0,
            raw_text=" | ".join(raw_texts),
            reason="stage_pattern_not_matched",
        )

    @staticmethod
    def _strip_left_coin_blob(crop_bgr: np.ndarray) -> np.ndarray:
        """Remove leftmost coin icon from centered `[coin] [digits]` gold pill via adaptive bright-column gap."""
        h, w = crop_bgr.shape[:2]
        if w < 12 or h < 6:
            return crop_bgr
        inner = crop_bgr[int(h * 0.15) : int(h * 0.85), :]
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        thr = max(70.0, float(np.percentile(gray, 95)) * 0.62)
        col_bright = np.max(gray, axis=0) > thr

        runs: list[tuple[int, int]] = []
        in_run = False
        start = 0
        for x, val in enumerate(col_bright):
            if val and not in_run:
                in_run = True
                start = x
            elif not val and in_run:
                in_run = False
                if x - start >= 2:
                    runs.append((start, x))
        if in_run and w - start >= 2:
            runs.append((start, w))

        if len(runs) >= 2:
            coin_x1, coin_x2 = runs[0]
            next_x1 = runs[1][0]
            if next_x1 - coin_x2 >= 1 and coin_x2 < int(w * 0.68):
                cut_x = max(0, next_x1 - 2)
                return crop_bgr[:, cut_x:]
        return crop_bgr

    def _recognize_gold(self, frame_bgr: np.ndarray) -> FieldObservation[int]:
        crop = self.roi_profile.crop(frame_bgr, "gold")
        digits_crop = self._strip_left_coin_blob(crop)
        raw_texts: list[str] = []

        for variant in (digits_crop, self._enhance_bright_text(digits_crop), self._binarize_white_digits(digits_crop)):
            txt, conf = self._ocr_rec_fast(variant, target_h=44, pad=4)
            if txt:
                raw_texts.append(txt)
            cleaned = (
                txt.replace("。", "0")
                .replace("O", "0")
                .replace("o", "0")
                .replace("I", "1")
                .replace("l", "1")
                .replace("S", "5")
            )
            nums = re.findall(r"\d+", cleaned)
            if nums and conf >= 0.65:
                cand = int(nums[-1])
                if 0 <= cand <= 300:
                    return FieldObservation(
                        value=cand,
                        status=ObservationStatus.OBSERVED,
                        confidence=round(conf, 4),
                        raw_text=" | ".join(raw_texts),
                    )

        return FieldObservation(
            value=None,
            status=ObservationStatus.UNKNOWN,
            confidence=0.0,
            raw_text=" | ".join(raw_texts),
            reason="gold_not_readable",
        )

    def _recognize_level(self, frame_bgr: np.ndarray) -> FieldObservation[int]:
        crop = self.roi_profile.crop(frame_bgr, "level")
        raw_texts: list[str] = []

        for variant in (crop, self._enhance_bright_text(crop)):
            txt, conf = self._ocr_rec_fast(variant, target_h=44)
            if txt:
                raw_texts.append(txt)
            cleaned = (
                txt.replace("O", "0")
                .replace("I", "1")
                .replace("l", "1")
                .replace("了级", "3级")
                .replace("了 级", "3级")
            )
            m = re.search(r"(?:[Ll][Vv]\.?\s*|等级\s*)?(\d{1,2})(?:\s*级)", cleaned)
            if not m:
                m = re.fullmatch(r"\s*(\d{1,2})\s*", cleaned)
            if m and conf >= 0.62:
                cand = int(m.group(1))
                if 1 <= cand <= 11:
                    return FieldObservation(
                        value=cand,
                        status=ObservationStatus.OBSERVED,
                        confidence=round(conf, 4),
                        raw_text=" | ".join(raw_texts),
                    )

        return FieldObservation(
            value=None,
            status=ObservationStatus.UNKNOWN,
            confidence=0.0,
            raw_text=" | ".join(raw_texts),
            reason="level_not_readable",
        )

    # ---------- v3 Structural 8-Row + Avatar Lock HP Recognizer ----------

    @staticmethod
    def _extract_avatar_descriptor(avatar_bgr: np.ndarray) -> np.ndarray:
        """Compact normalized LAB descriptor for Tactician avatar cross-frame matching."""
        if avatar_bgr.size == 0:
            return np.zeros(1, dtype=np.float32)
        small = cv2.resize(avatar_bgr, (20, 20), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 0] = (lab[:, :, 0] - lab[:, :, 0].mean()) / (lab[:, :, 0].std() + 1e-5)
        lab[:, :, 1] = (lab[:, :, 1] - 128.0) / 32.0
        lab[:, :, 2] = (lab[:, :, 2] - 128.0) / 32.0
        vec = lab.reshape(-1)
        return vec / (np.linalg.norm(vec) + 1e-6)

    def _is_damage_meter_open(self, frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int) -> bool:
        """Detect when the right-side Damage Meter panel is open (local player HP pinned at row 0).

        In Damage Meter mode, the right avatar column (x=0.964..0.996, y=0.255..0.720) contains
        flat dark panel background / bar ends rather than 7 high-contrast Tactician avatars.
        """
        av_col = frame_bgr[
            int(vy + 0.255 * vh) : int(vy + 0.720 * vh),
            int(vx + 0.964 * vw) : int(vx + 0.996 * vw),
        ]
        if av_col.size == 0:
            return False
        gray = cv2.cvtColor(av_col, cv2.COLOR_BGR2GRAY)
        std_val = float(np.std(gray))
        mean_val = float(np.mean(gray))
        return std_val < 22.5 and mean_val < 65.0

    def _score_scoreboard_row(
        self, frame_bgr: np.ndarray, k: int, vx: int, vy: int, vw: int, vh: int
    ) -> tuple[float, np.ndarray, dict[str, float]]:
        """Compute structural geometry score + avatar descriptor for discrete scoreboard row k (0..7)."""
        h, w = frame_bgr.shape[:2]
        cy = int(round(vy + (self.SCOREBOARD_ROW0_Y + k * self.SCOREBOARD_ROW_STEP) * vh))

        def _norm_gold_ratio(patch: np.ndarray) -> float:
            if patch.size == 0:
                return 0.0
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            v_scale = 220.0 / max(float(np.percentile(hsv[:, :, 2], 98)), 55.0)
            v_n = np.clip(hsv[:, :, 2].astype(np.float32) * v_scale, 0, 255)
            mask = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 55) & (v_n >= 95)
            return float(np.mean(mask))

        # Feature 1: Outer enlarged avatar arc at |dy| = 0.026..0.033*vh (ONLY local player's 1.35x circle reaches here)
        dy1, dy2 = int(round(0.026 * vh)), int(round(0.033 * vh))
        arc_top = frame_bgr[max(0, cy - dy2) : max(1, cy - dy1), int(vx + 0.963 * vw) : int(vx + 0.987 * vw)]
        arc_bot = frame_bgr[min(h - 1, cy + dy1) : min(h, cy + dy2), int(vx + 0.963 * vw) : int(vx + 0.987 * vw)]
        arcs = np.vstack([arc_top, arc_bot]) if (arc_top.size > 0 and arc_bot.size > 0) else np.zeros((1, 1, 3), np.uint8)
        outer_arc_gold = _norm_gold_ratio(arcs)

        # Feature 2: Enlarged HP pill top/bottom horizontal gold rim minus pill interior gold
        rdy = int(round(0.017 * vh))
        rim_t = frame_bgr[max(0, cy - rdy - 2) : max(1, cy - rdy + 2), int(vx + 0.924 * vw) : int(vx + 0.954 * vw)]
        rim_b = frame_bgr[min(h - 1, cy + rdy - 2) : min(h, cy + rdy + 2), int(vx + 0.924 * vw) : int(vx + 0.954 * vw)]
        rims = np.vstack([rim_t, rim_b]) if (rim_t.size > 0 and rim_b.size > 0) else np.zeros((1, 1, 3), np.uint8)
        rim_gold = _norm_gold_ratio(rims)

        idy = int(round(0.011 * vh))
        interior = frame_bgr[max(0, cy - idy) : min(h, cy + idy), int(vx + 0.927 * vw) : int(vx + 0.954 * vw)]
        int_gold = _norm_gold_ratio(interior)
        pill_dark = float(np.mean(cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY) < 90)) if interior.size > 0 else 0.0
        pill_rim_contrast = max(0.0, rim_gold - int_gold)

        # Feature 3: Left diamond tip of player's enlarged HP pill (x=0.915..0.926)
        tip = frame_bgr[max(0, cy - int(0.016 * vh)) : min(h, cy + int(0.016 * vh)), int(vx + 0.915 * vw) : int(vx + 0.926 * vw)]
        tip_gold = _norm_gold_ratio(tip)

        # Avatar inner crop for cross-frame tracking (x=0.962..0.988, cy +- 0.018*vh)
        av_dy = int(round(0.018 * vh))
        av_patch = frame_bgr[max(0, cy - av_dy) : min(h, cy + av_dy), int(vx + 0.962 * vw) : int(vx + 0.988 * vw)]
        av_feat = self._extract_avatar_descriptor(av_patch)

        struct_score = (2.5 * outer_arc_gold + 2.0 * pill_rim_contrast + 1.5 * tip_gold) * (
            0.35 + 0.65 * min(1.0, pill_dark / 0.50)
        )
        feats = {
            "outer_arc": round(outer_arc_gold, 3),
            "pill_rim": round(pill_rim_contrast, 3),
            "tip": round(tip_gold, 3),
            "dark": round(pill_dark, 2),
        }
        return float(struct_score), av_feat, feats

    def _ocr_hp_pill_at_row(
        self, frame_bgr: np.ndarray, k: int, vx: int, vy: int, vw: int, vh: int, allow_right_trim: bool = False
    ) -> tuple[Optional[int], float, str]:
        """Run fast rec-only OCR on discrete row k's enlarged HP pill (x=0.927..0.956)."""
        h, w = frame_bgr.shape[:2]
        cy = int(round(vy + (self.SCOREBOARD_ROW0_Y + k * self.SCOREBOARD_ROW_STEP) * vh))
        pill_h = max(14, int(round(0.036 * vh)))
        py1 = max(0, cy - pill_h // 2)
        py2 = min(h, py1 + pill_h)
        pill = frame_bgr[py1:py2, int(vx + 0.927 * vw) : int(vx + 0.956 * vw)]
        if pill.size == 0:
            return None, 0.0, ""

        variants: list[np.ndarray] = [
            pill,
            self._enhance_bright_text(pill),
            self._binarize_white_digits(pill),
        ]
        # If high-confidence player row has left-edge danmaku touching the pill (e.g. '爽40'),
        # also try trimming the leftmost 22% where danmaku intrudes.
        if allow_right_trim and pill.shape[1] >= 16:
            variants.append(pill[:, int(pill.shape[1] * 0.22) :])

        raw_parts: list[str] = []
        single_fallback: Optional[tuple[int, float, str]] = None
        for idx, variant in enumerate(variants):
            txt, conf = self._ocr_rec_fast(variant, target_h=44, pad=4)
            if txt:
                raw_parts.append(txt)
            stripped = txt.strip()
            if not stripped or re.search(r"[\u4e00-\u9fff]", stripped) or re.search(r"[A-Za-z]{2,}", stripped):
                continue
            cleaned = (
                stripped.replace("O", "0")
                .replace("o", "0")
                .replace("I", "1")
                .replace("l", "1")
                .replace("i", "1")
            )
            nums = re.findall(r"\d{1,3}", cleaned)
            if nums and conf >= 0.65:
                cand = int(nums[-1])
                if 0 <= cand <= 130:
                    # Guard against left/right digit truncation (e.g. '71' -> '1') on raw colored crop:
                    # if an early variant returns a 1-digit value (<10), verify against binarized variant first.
                    if cand < 10 and idx < 2:
                        if single_fallback is None or conf > single_fallback[1]:
                            single_fallback = (cand, round(conf, 4), txt)
                        continue
                    return cand, round(conf, 4), txt
        if single_fallback is not None:
            return single_fallback
        return None, 0.0, " | ".join(raw_parts)

    def _recognize_hp(self, frame_bgr: np.ndarray, source_id: str = "") -> FieldObservation[int]:
        """Locate local player's HP row via Damage Meter check + 8-row structural geometry + optional avatar lock."""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)

        # Auto-reset avatar lock if source video changed
        if self.enable_avatar_lock and source_id and self._locked_source_id and source_id != self._locked_source_id:
            self.reset_tracking()

        # 1. Damage Meter Mode -> local player's HP pill is ALWAYS pinned at row 0
        if self._is_damage_meter_open(frame_bgr, vx, vy, vw, vh):
            val, conf, raw_txt = self._ocr_hp_pill_at_row(frame_bgr, 0, vx, vy, vw, vh, allow_right_trim=True)
            if val is not None:
                # Also lock avatar from pinned row 0 if not yet locked
                if self.enable_avatar_lock and self._locked_avatar_feat is None:
                    _, av_feat, _ = self._score_scoreboard_row(frame_bgr, 0, vx, vy, vw, vh)
                    if av_feat.size > 1:
                        self._locked_avatar_feat = av_feat
                        self._locked_source_id = source_id
                self._last_hp_row = 0
                return FieldObservation(
                    value=val,
                    status=ObservationStatus.OBSERVED,
                    confidence=conf,
                    raw_text=f"dm_r0:{raw_txt}",
                )
            return FieldObservation(
                value=None,
                status=ObservationStatus.UNKNOWN,
                confidence=0.0,
                raw_text=f"dm_r0:{raw_txt}",
                reason="dm_row0_hp_unreadable",
            )

        # 2. Score all 8 discrete scoreboard rows (k=0..7)
        scored: list[tuple[float, float, float, int, np.ndarray]] = []
        for k in range(8):
            s_struct, av_feat, _ = self._score_scoreboard_row(frame_bgr, k, vx, vy, vw, vh)
            av_sim = 0.0
            if (
                self.enable_avatar_lock
                and self._locked_avatar_feat is not None
                and av_feat.shape == self._locked_avatar_feat.shape
            ):
                av_sim = float(np.dot(av_feat, self._locked_avatar_feat))
            # Bounded avatar bonus (+0.28 max) so identical avatars are still disambiguated by row geometry!
            total_sc = s_struct + (0.28 * max(0.0, av_sim) if self.enable_avatar_lock else 0.0)
            scored.append((total_sc, s_struct, av_sim, k, av_feat))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_total, top_struct, top_sim, top_k, top_av = scored[0]
        second_total, second_struct, _, second_k, _ = scored[1]

        # Reject non-scoreboard frames (e.g. loading/cutscene where all rows have near-zero structural signal)
        if top_struct < 0.14 and top_total < 0.25:
            return FieldObservation(
                value=None,
                status=ObservationStatus.UNKNOWN,
                confidence=0.0,
                raw_text=f"max_struct={top_struct:.2f}",
                reason="scoreboard_not_visible",
            )

        # Check automatic re-localization if locked avatar similarity collapsed while another row dominates structurally
        struct_sorted = sorted(scored, key=lambda x: x[1], reverse=True)
        if (
            self.enable_avatar_lock
            and self._locked_avatar_feat is not None
            and top_sim < 0.40
            and (struct_sorted[0][1] - struct_sorted[1][1]) >= 0.20
        ):
            self._locked_avatar_feat = struct_sorted[0][4]
            self._locked_source_id = source_id
            top_k = struct_sorted[0][3]
            top_struct = struct_sorted[0][1]
            top_av = struct_sorted[0][4]

        # Try top-1 candidate first (usually 1 rec-only call ~15ms); fallback to #2 only if #1 fails OCR
        raw_log: list[str] = []
        cand_list = [(top_k, top_struct, top_av, (top_total - second_total) >= 0.12)]
        if second_total >= 0.20:
            cand_list.append((second_k, second_struct, scored[1][4], False))

        for row_k, row_struct, row_av, is_dominant in cand_list:
            val, conf, raw_txt = self._ocr_hp_pill_at_row(
                frame_bgr, row_k, vx, vy, vw, vh, allow_right_trim=is_dominant
            )
            if raw_txt:
                raw_log.append(f"r{row_k}:{raw_txt}")
            if val is not None:
                # Lock or gently EMA-update local player's Tactician avatar on confident structural hit
                if self.enable_avatar_lock and row_struct >= 0.28 and row_av.size > 1:
                    if self._locked_avatar_feat is None:
                        self._locked_avatar_feat = row_av.copy()
                        self._locked_source_id = source_id
                    elif is_dominant:
                        blended = 0.85 * self._locked_avatar_feat + 0.15 * row_av
                        self._locked_avatar_feat = blended / (np.linalg.norm(blended) + 1e-6)
                self._last_hp_row = row_k
                return FieldObservation(
                    value=val,
                    status=ObservationStatus.OBSERVED,
                    confidence=conf,
                    raw_text=f"r{row_k}:{raw_txt}",
                )

        return FieldObservation(
            value=None,
            status=ObservationStatus.UNKNOWN,
            confidence=0.0,
            raw_text=" | ".join(raw_log),
            reason="player_hp_pill_not_confident",
        )

    def _recognize_shop_slot(self, frame_bgr: np.ndarray, slot_idx: int) -> ShopSlotObservation:
        slot_key = f"shop_slot_{slot_idx}"
        if slot_key not in self.roi_profile.regions:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.UNKNOWN,
                status=ObservationStatus.UNKNOWN,
                reason="roi_missing",
            )
        card = self.roi_profile.crop(frame_bgr, slot_key)
        ch, cw = card.shape[:2]
        if ch < 20 or cw < 20:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.UNKNOWN,
                status=ObservationStatus.UNKNOWN,
                reason="crop_too_small",
            )

        art_crop = card[int(ch * 0.04) : int(ch * 0.72), int(cw * 0.04) : int(cw * 0.96)]
        name_crop = card[int(ch * 0.74) : int(ch * 0.98), int(cw * 0.02) : int(cw * 0.78)]
        cost_crop = card[int(ch * 0.74) : int(ch * 0.98), int(cw * 0.81) : int(cw * 0.98)]

        gray = cv2.cvtColor(art_crop, cv2.COLOR_BGR2GRAY)
        mean_v = float(np.mean(gray))
        std_v = float(np.std(gray))
        name_gray = cv2.cvtColor(name_crop, cv2.COLOR_BGR2GRAY)
        name_gray_p95 = float(np.percentile(name_gray, 95))

        # Empty/bought slots have uniform low-contrast artwork (std<=6.3) and no bright text in name bar (p95<=23),
        # whereas even 0-gold dimmed champion cards have art std>=19 and name_bar p95>=85.
        if mean_v < 26.0 and std_v < 12.0 and name_gray_p95 < 55.0:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.EMPTY_OR_BOUGHT,
                status=ObservationStatus.OBSERVED,
                confidence=0.95,
                reason=f"dark_empty_slot(v={mean_v:.1f},std={std_v:.1f},nb95={name_gray_p95:.1f})",
            )

        primary_name_img = self._stretch_contrast(name_crop) if name_gray_p95 < 165.0 else name_crop
        ocr_txt, ocr_conf = self._ocr_rec_fast(primary_name_img, target_h=44, pad=3)
        matched_entry, name_score = self.catalog.match_champion_name(ocr_txt, min_score=0.55)

        cost_hint: Optional[int] = None
        if matched_entry is None or name_score < 0.88:
            cost_txt, cost_conf = self._ocr_rec_fast(self._mask_gold_coin(cost_crop), target_h=40, pad=2)
            digits = re.findall(r"[1-7]", cost_txt)
            if digits and cost_conf >= 0.62:
                cost_hint = int(digits[-1])
            retry_img = self._enhance_bright_text(name_crop) if name_gray_p95 >= 165.0 else name_crop
            ocr_txt2, ocr_conf2 = self._ocr_rec_fast(retry_img, target_h=44, pad=3)
            e2, s2 = self.catalog.match_champion_name(ocr_txt2, cost_hint=cost_hint, min_score=0.55)
            if e2 is not None and (matched_entry is None or (s2 + ocr_conf2) > (name_score + ocr_conf)):
                ocr_txt, ocr_conf, matched_entry, name_score = ocr_txt2, ocr_conf2, e2, s2
            elif matched_entry is not None and cost_hint is not None:
                matched_entry, name_score = self.catalog.match_champion_name(
                    ocr_txt, cost_hint=cost_hint, min_score=0.55
                )

        vis_entry, vis_score = self.art_matcher.match(art_crop, cost_hint=cost_hint)

        if matched_entry is None and ocr_txt and vis_entry is not None and vis_score >= 0.66:
            if any(ch in vis_entry.name for ch in ocr_txt if "\u4e00" <= ch <= "\u9fff"):
                return ShopSlotObservation(
                    slot_index=slot_idx,
                    state=ShopSlotState.CHAMPION,
                    status=ObservationStatus.OBSERVED,
                    champion_id=vis_entry.champion_id,
                    champion_name=vis_entry.name,
                    cost=cost_hint or vis_entry.tier,
                    confidence=round(min(0.90, vis_score + 0.12), 4),
                    ocr_text=ocr_txt,
                    ocr_score=round(ocr_conf, 4),
                    visual_match_id=vis_entry.champion_id,
                    visual_score=vis_score,
                    reason="ocr_visual_consensus",
                )

        if matched_entry is not None:
            combined_conf = 0.72 * name_score + 0.28 * ocr_conf
            if vis_entry is not None and vis_entry.name == matched_entry.name:
                combined_conf = min(1.0, combined_conf + 0.08)
                matched_entry = vis_entry
            if combined_conf >= 0.62:
                return ShopSlotObservation(
                    slot_index=slot_idx,
                    state=ShopSlotState.CHAMPION,
                    status=ObservationStatus.OBSERVED,
                    champion_id=matched_entry.champion_id,
                    champion_name=matched_entry.name,
                    cost=cost_hint or matched_entry.tier,
                    confidence=round(min(combined_conf, 1.0), 4),
                    ocr_text=ocr_txt,
                    ocr_score=round(ocr_conf, 4),
                    visual_match_id=vis_entry.champion_id if vis_entry else None,
                    visual_score=vis_score,
                )

        name_mean = float(np.mean(name_gray))
        if not ocr_txt and name_mean < 32.0 and std_v < 14.0 and name_gray_p95 < 65.0:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.EMPTY_OR_BOUGHT,
                status=ObservationStatus.OBSERVED,
                confidence=0.82,
                ocr_text="",
                reason=f"no_text_dark_bar(v={name_mean:.1f})",
            )

        if vis_entry is not None and vis_score >= 0.82:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.CHAMPION,
                status=ObservationStatus.OBSERVED,
                champion_id=vis_entry.champion_id,
                champion_name=vis_entry.name,
                cost=cost_hint or vis_entry.tier,
                confidence=vis_score,
                ocr_text=ocr_txt,
                ocr_score=round(ocr_conf, 4),
                visual_match_id=vis_entry.champion_id,
                visual_score=vis_score,
                reason="visual_art_rescue",
            )

        return ShopSlotObservation(
            slot_index=slot_idx,
            state=ShopSlotState.UNKNOWN,
            status=ObservationStatus.UNKNOWN,
            confidence=round(max(name_score, vis_score), 4),
            ocr_text=ocr_txt,
            ocr_score=round(ocr_conf, 4),
            visual_match_id=vis_entry.champion_id if vis_entry else None,
            visual_score=vis_score,
            reason="low_confidence_or_occluded",
        )

    # ---------- Full P0 Frame Recognition ----------

    def _hp_dirty_thumb(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Compact grayscale fingerprint of the active HP pill (or full scoreboard when row unknown)."""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)
        if self._last_hp_row is not None and 0 <= self._last_hp_row <= 7:
            cy = int(round(vy + (self.SCOREBOARD_ROW0_Y + self._last_hp_row * self.SCOREBOARD_ROW_STEP) * vh))
            pill_h = max(14, int(round(0.038 * vh)))
            py1 = max(0, cy - pill_h // 2)
            py2 = min(h, py1 + pill_h)
            pill = frame_bgr[py1:py2, int(vx + 0.920 * vw) : int(vx + 0.992 * vw)]
            return self._roi_thumb(pill, (36, 16))
        strip = frame_bgr[
            int(vy + 0.155 * vh) : int(vy + 0.755 * vh),
            int(vx + 0.920 * vw) : int(vx + 0.996 * vw),
        ]
        return self._roi_thumb(strip, (32, 64))

    def recognize(
        self,
        frame_bgr: np.ndarray,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        source_id: str = "",
    ) -> P0Observation:
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        sub: dict[str, float] = {}

        if self.enable_dirty_roi_cache:
            if source_id and self._cache_source_id and source_id != self._cache_source_id:
                self._roi_thumbs.clear()
                self._roi_obs.clear()
                self._roi_step.clear()
                self._cache_step = 0
            if source_id:
                self._cache_source_id = source_id
            self._cache_step += 1

        valid, scene_reason = self._check_scene_valid(frame_bgr)
        if not valid:
            return P0Observation(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                source_id=source_id,
                frame_width=w,
                frame_height=h,
                scene_valid=False,
                scene_reason=scene_reason,
                shop=[
                    ShopSlotObservation(
                        slot_index=i,
                        state=ShopSlotState.UNKNOWN,
                        status=ObservationStatus.UNKNOWN,
                        reason=scene_reason,
                    )
                    for i in range(5)
                ],
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        t0 = time.perf_counter()
        level_vis, gold_vis, shop_vis = self._detect_bottom_hud_state(frame_bgr)
        sub["gate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        stg_thumb = self._roi_thumb(self.roi_profile.crop(frame_bgr, "stage"), (28, 12)) if self.enable_dirty_roi_cache else None
        cached_stg = self._try_dirty_cache("stage", stg_thumb, mad_thresh=2.0, p95_thresh=10.0, max_thresh=30.0) if stg_thumb is not None else None
        if cached_stg is not None:
            stage = cached_stg  # type: ignore[assignment]
        else:
            stage = self._recognize_stage(frame_bgr)
            if stg_thumb is not None:
                self._store_dirty_cache("stage", stg_thumb, stage, cacheable=(stage.status == ObservationStatus.OBSERVED))
        sub["stage_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        hp_thumb = self._hp_dirty_thumb(frame_bgr) if self.enable_dirty_roi_cache else None
        cached_hp = self._try_dirty_cache("hp", hp_thumb, mad_thresh=2.2, p95_thresh=11.0, max_thresh=28.0) if hp_thumb is not None else None
        if cached_hp is not None:
            hp = cached_hp  # type: ignore[assignment]
        else:
            hp = self._recognize_hp(frame_bgr, source_id=source_id)
            if self.enable_dirty_roi_cache:
                # Re-anchor thumb to newly recognized row if row changed
                new_hp_thumb = self._hp_dirty_thumb(frame_bgr)
                self._store_dirty_cache("hp", new_hp_thumb, hp, cacheable=(hp.status == ObservationStatus.OBSERVED))
        sub["hp_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if gold_vis:
            t0 = time.perf_counter()
            gld_thumb = self._roi_thumb(self.roi_profile.crop(frame_bgr, "gold"), (28, 12)) if self.enable_dirty_roi_cache else None
            cached_gld = self._try_dirty_cache("gold", gld_thumb, mad_thresh=1.8, p95_thresh=9.0, max_thresh=26.0) if gld_thumb is not None else None
            if cached_gld is not None:
                gold = cached_gld  # type: ignore[assignment]
            else:
                gold = self._recognize_gold(frame_bgr)
                if gld_thumb is not None:
                    self._store_dirty_cache("gold", gld_thumb, gold, cacheable=(gold.status == ObservationStatus.OBSERVED))
            sub["gold_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            sub["gold_ms"] = 0.0
            gold = FieldObservation(status=ObservationStatus.UNKNOWN, reason="gold_hud_hidden")
            if self.enable_dirty_roi_cache:
                self._store_dirty_cache("gold", np.zeros((1, 1), np.uint8), gold, cacheable=False)

        if level_vis:
            t0 = time.perf_counter()
            lvl_thumb = self._roi_thumb(self.roi_profile.crop(frame_bgr, "level"), (28, 12)) if self.enable_dirty_roi_cache else None
            cached_lvl = self._try_dirty_cache("level", lvl_thumb, mad_thresh=1.8, p95_thresh=9.0, max_thresh=26.0) if lvl_thumb is not None else None
            if cached_lvl is not None:
                level = cached_lvl  # type: ignore[assignment]
            else:
                level = self._recognize_level(frame_bgr)
                if lvl_thumb is not None:
                    self._store_dirty_cache("level", lvl_thumb, level, cacheable=(level.status == ObservationStatus.OBSERVED))
            sub["level_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            sub["level_ms"] = 0.0
            level = FieldObservation(status=ObservationStatus.UNKNOWN, reason="level_hud_hidden")
            if self.enable_dirty_roi_cache:
                self._store_dirty_cache("level", np.zeros((1, 1), np.uint8), level, cacheable=False)

        if shop_vis:
            t0 = time.perf_counter()
            shop: list[ShopSlotObservation] = []
            for i in range(5):
                skey = f"shop_slot_{i}"
                s_thumb = (
                    self._roi_thumb(self.roi_profile.crop(frame_bgr, skey), (36, 22))
                    if (self.enable_dirty_roi_cache and skey in self.roi_profile.regions)
                    else None
                )
                cached_s = (
                    self._try_dirty_cache(skey, s_thumb, mad_thresh=2.8, p95_thresh=14.0, max_thresh=42.0)
                    if s_thumb is not None
                    else None
                )
                if cached_s is not None:
                    slot_obs = cached_s  # type: ignore[assignment]
                else:
                    slot_obs = self._recognize_shop_slot(frame_bgr, i)
                    if s_thumb is not None:
                        self._store_dirty_cache(
                            skey,
                            s_thumb,
                            slot_obs,
                            cacheable=(slot_obs.status == ObservationStatus.OBSERVED),
                        )
                shop.append(slot_obs)
            sub["shop_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            sub["shop_ms"] = 0.0
            shop = [
                ShopSlotObservation(
                    slot_index=i,
                    state=ShopSlotState.UNKNOWN,
                    status=ObservationStatus.UNKNOWN,
                    reason="shop_cards_hidden",
                )
                for i in range(5)
            ]
            if self.enable_dirty_roi_cache:
                for i in range(5):
                    self._store_dirty_cache(f"shop_slot_{i}", np.zeros((1, 1), np.uint8), shop[i], cacheable=False)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return P0Observation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            source_id=source_id,
            frame_width=w,
            frame_height=h,
            scene_valid=True,
            scene_reason="" if shop_vis else ("sell_or_modal" if level_vis else "hud_hidden"),
            stage=stage,
            gold=gold,
            level=level,
            hp=hp,
            shop=shop,
            latency_ms=total_ms,
            sub_latencies_ms=sub,
        )
