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
    """Pure-vision P0 recognizer v3.3.1 for TFT PC Set 19 16:9 frames."""

    # Fixed normalized y-centers of the 8 right-scoreboard slots in Set 19 16:9 HUD
    SCOREBOARD_ROW0_Y = 0.190
    SCOREBOARD_ROW_STEP = 0.0735
    # Official Riot PC TFT centered-shop / minimap-hidden horizontal offset (+3.52% viewport width)
    BOTTOM_HUD_CENTERED_DX = 0.0352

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
        # Auto-detected bottom HUD horizontal offset (0.0 standard minimap-ON vs +0.0352 centered shop)
        self._locked_hud_dx: Optional[float] = None
        self._locked_hud_source_id: str = ""
        self._last_hud_dx: float = 0.0
        # Optional causal Dirty-ROI cache (only used when enable_dirty_roi_cache=True)
        self._cache_source_id: str = ""
        self._cache_shape: tuple[int, int] = (0, 0)
        self._cache_last_fidx: int = -1
        self._cache_step: int = 0
        self._roi_thumbs: dict[str, np.ndarray] = {}
        self._roi_obs: dict[str, object] = {}
        self._roi_step: dict[str, int] = {}
        self._last_fresh_val: dict[str, object] = {}

    def _clear_dirty_cache(self) -> None:
        self._cache_step = 0
        self._roi_thumbs.clear()
        self._roi_obs.clear()
        self._roi_step.clear()
        self._last_fresh_val.clear()

    def reset_tracking(self) -> None:
        """Reset cross-frame Tactician avatar lock, HUD layout lock, and Dirty-ROI cache."""
        self._locked_avatar_feat = None
        self._locked_source_id = ""
        self._last_hp_row = None
        self._locked_hud_dx = None
        self._locked_hud_source_id = ""
        self._last_hud_dx = 0.0
        self._cache_source_id = ""
        self._cache_shape = (0, 0)
        self._cache_last_fidx = -1
        self._clear_dirty_cache()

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
            # Mark replayed observation explicitly so CausalGameStateTracker never counts it as a new vote
            return prev_obs.model_copy(update={"from_cache": True})  # type: ignore[attr-defined]
        return None

    def _store_dirty_cache(
        self,
        key: str,
        thumb: np.ndarray,
        obs: object,
        cacheable: bool,
        require_stability: bool = False,
        fresh_val: object = None,
    ) -> None:
        if not self.enable_dirty_roi_cache:
            return
        if not cacheable:
            # Never cache UNKNOWN/rejected observations; force fresh OCR next frame
            self._roi_thumbs.pop(key, None)
            self._roi_obs.pop(key, None)
            self._roi_step.pop(key, None)
            return
        if require_stability:
            prev_val = self._last_fresh_val.get(key)
            self._last_fresh_val[key] = fresh_val
            # Do not cache a newly changed value on its 1st fresh observation so frame 2 always re-verifies
            if prev_val is not None and fresh_val != prev_val:
                self._roi_thumbs.pop(key, None)
                self._roi_obs.pop(key, None)
                self._roi_step.pop(key, None)
                return
        self._roi_thumbs[key] = thumb
        self._roi_obs[key] = obs
        self._roi_step[key] = self._cache_step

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

    def _score_bottom_hud_dx(
        self, frame_bgr: np.ndarray, dx: float, vx: int, vy: int, vw: int, vh: int
    ) -> float:
        """Score structural match of the bottom TFT shop HUD at horizontal offset dx (0.0 or +0.0352)."""
        def _gold_line(x1: float, x2: float, y1: float = 0.845, y2: float = 0.853) -> float:
            p = frame_bgr[int(vy + y1 * vh) : int(vy + y2 * vh), int(vx + x1 * vw) : int(vx + x2 * vw)]
            if p.size == 0:
                return 0.0
            hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
            m = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 65)
            return float(np.max(np.mean(m, axis=1)))

        def _dark_frac(x1: float, x2: float, y1: float, y2: float) -> float:
            p = frame_bgr[int(vy + y1 * vh) : int(vy + y2 * vh), int(vx + x1 * vw) : int(vx + x2 * vw)]
            if p.size == 0:
                return 0.0
            g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
            return float(np.mean(g < 65))

        gl_left = _gold_line(0.142 + dx, 0.173 + dx)
        gl_right = _gold_line(0.742 + dx, 0.775 + dx)
        vl_p = frame_bgr[int(vy + 0.855 * vh) : int(vy + 0.985 * vh), int(vx + (0.137 + dx) * vw) : int(vx + (0.143 + dx) * vw)]
        vr_p = frame_bgr[int(vy + 0.855 * vh) : int(vy + 0.985 * vh), int(vx + (0.774 + dx) * vw) : int(vx + (0.780 + dx) * vw)]
        vl = 0.0
        if vl_p.size > 0:
            vhsv = cv2.cvtColor(vl_p, cv2.COLOR_BGR2HSV)
            vl = float(np.max(np.mean((vhsv[:, :, 0] >= 12) & (vhsv[:, :, 0] <= 38) & (vhsv[:, :, 1] >= 40) & (vhsv[:, :, 2] >= 60), axis=0)))
        vr = 0.0
        if vr_p.size > 0:
            vhsv = cv2.cvtColor(vr_p, cv2.COLOR_BGR2HSV)
            vr = float(np.max(np.mean((vhsv[:, :, 0] >= 12) & (vhsv[:, :, 0] <= 38) & (vhsv[:, :, 1] >= 40) & (vhsv[:, :, 2] >= 60), axis=0)))

        dl = _dark_frac(0.144 + dx, 0.173 + dx, 0.812, 0.842)
        dr = _dark_frac(0.742 + dx, 0.774 + dx, 0.955, 0.988)
        return 1.5 * gl_left + 1.5 * gl_right + 1.5 * vl + 1.5 * vr + 0.8 * dl + 0.8 * dr

    def _detect_bottom_hud_dx(self, frame_bgr: np.ndarray, source_id: str = "") -> float:
        """Auto-detect standard minimap-ON (dx=0.0) vs centered-shop / minimap-hidden (dx=+0.0352) PC TFT HUD."""
        if source_id and self._locked_hud_source_id and source_id != self._locked_hud_source_id:
            self._locked_hud_dx = None
            self._locked_hud_source_id = ""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)
        s0 = self._score_bottom_hud_dx(frame_bgr, 0.0, vx, vy, vw, vh)
        s1 = self._score_bottom_hud_dx(frame_bgr, self.BOTTOM_HUD_CENTERED_DX, vx, vy, vw, vh)
        cand_dx = self.BOTTOM_HUD_CENTERED_DX if s1 > s0 else 0.0
        if self._locked_hud_dx is not None:
            # Keep locked match alignment unless a strong, unobstructed layout flip is observed
            if cand_dx != self._locked_hud_dx and max(s0, s1) >= 3.2 and abs(s1 - s0) >= 0.80:
                self._locked_hud_dx = cand_dx
            return self._locked_hud_dx
        if max(s0, s1) >= 2.2 and abs(s1 - s0) >= 0.45:
            if source_id:
                self._locked_hud_dx = cand_dx
                self._locked_hud_source_id = source_id
            return cand_dx
        return self.BOTTOM_HUD_CENTERED_DX if (s1 - s0) >= 0.45 else 0.0

    def _detect_bottom_hud_state(self, frame_bgr: np.ndarray, dx_norm: float = 0.0) -> tuple[bool, bool, bool]:
        """Color-invariant HUD gate returning (level_bar_visible, gold_visible, shop_cards_visible)."""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)

        # Measure brightness/darkness strictly on the OPAQUE left level/XP box (x=0.142..0.242),
        # excluding the translucent shop-odds strip (x=0.242..0.440) that lets bright arena skins bleed through.
        lvl_bar = frame_bgr[
            int(vy + 0.812 * vh) : int(vy + 0.848 * vh),
            int(vx + (0.142 + dx_norm) * vw) : int(vx + (0.242 + dx_norm) * vw),
        ]
        top_border_left = frame_bgr[
            int(vy + 0.807 * vh) : int(vy + 0.816 * vh),
            int(vx + (0.142 + dx_norm) * vw) : int(vx + (0.242 + dx_norm) * vw),
        ]
        top_border_full = frame_bgr[
            int(vy + 0.807 * vh) : int(vy + 0.816 * vh),
            int(vx + (0.142 + dx_norm) * vw) : int(vx + (0.440 + dx_norm) * vw),
        ]
        left_btns = frame_bgr[
            int(vy + 0.860 * vh) : int(vy + 0.990 * vh),
            int(vx + (0.145 + dx_norm) * vw) : int(vx + (0.242 + dx_norm) * vw),
        ]
        gold_pill = frame_bgr[
            int(vy + 0.812 * vh) : int(vy + 0.848 * vh),
            int(vx + (0.465 + dx_norm) * vw) : int(vx + (0.530 + dx_norm) * vw),
        ]
        if (
            lvl_bar.size == 0
            or top_border_left.size == 0
            or top_border_full.size == 0
            or left_btns.size == 0
            or gold_pill.size == 0
        ):
            return False, False, False

        lvl_gray = cv2.cvtColor(lvl_bar, cv2.COLOR_BGR2GRAY)
        bar_mean = float(np.mean(lvl_gray))
        bar_dark_frac = float(np.mean(lvl_gray < 65))
        top_left_gray = cv2.cvtColor(top_border_left, cv2.COLOR_BGR2GRAY).astype(np.float32)
        horiz_edge_left = float(np.mean(np.max(top_left_gray, axis=0) - np.min(top_left_gray, axis=0)))
        top_full_gray = cv2.cvtColor(top_border_full, cv2.COLOR_BGR2GRAY).astype(np.float32)
        horiz_edge_full = float(np.mean(np.max(top_full_gray, axis=0) - np.min(top_full_gray, axis=0)))

        bar_p98 = float(np.percentile(lvl_gray, 98))
        level_bar_visible = (
            (bar_mean < 58.0)
            and (bar_dark_frac > 0.70)
            and (bar_p98 > 80.0)
            and (horiz_edge_left > 32.0)
            and (horiz_edge_full > 12.0)
        )

        if not level_bar_visible:
            return False, False, False

        # Reject completed/component/artifact Item Anvil choice popups:
        # their warm brown-olive choice tray (brown_anvil 0.62-0.70 vs <=0.06 on normal/dimmed/sell shops)
        # covers the shop cards and replaces gold with '选择一个' while leaving level_bar visible on the left.
        shop_strip = frame_bgr[
            int(vy + 0.860 * vh) : int(vy + 0.985 * vh),
            int(vx + (0.245 + dx_norm) * vw) : int(vx + (0.775 + dx_norm) * vw),
        ]
        if shop_strip.size > 0:
            sh_hsv = cv2.cvtColor(shop_strip, cv2.COLOR_BGR2HSV)
            brown_anvil = float(
                np.mean(
                    (sh_hsv[:, :, 0] >= 14)
                    & (sh_hsv[:, :, 0] <= 32)
                    & (sh_hsv[:, :, 1] >= 40)
                    & (sh_hsv[:, :, 2] >= 35)
                    & (sh_hsv[:, :, 2] <= 115)
                )
            )
            if brown_anvil >= 0.35:
                return level_bar_visible, False, False

        gold_gray = cv2.cvtColor(gold_pill, cv2.COLOR_BGR2GRAY)
        gold_dark_frac = float(np.mean(gold_gray < 75))
        gold_visible = gold_dark_frac > 0.50

        btn_gray = cv2.cvtColor(left_btns, cv2.COLOR_BGR2GRAY)
        btn_edges = cv2.Canny(btn_gray, 35, 100)
        btn_edge_density = float(np.mean(btn_edges > 0))
        bh = btn_gray.shape[0]
        top_half_std = float(np.std(btn_gray[: bh // 2, :]))
        bot_half_std = float(np.std(btn_gray[bh // 2 :, :]))
        # 9.0 std tolerates dimmed Team Planner modals (std ~11.0, edge ~0.15) while rejecting sell overlays (std ~1.0)
        has_left_buttons = (btn_edge_density >= 0.045) and (top_half_std >= 9.0) and (bot_half_std >= 9.0)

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

    def _recognize_gold(self, frame_bgr: np.ndarray, dx_norm: float = 0.0) -> FieldObservation[int]:
        crop = self.roi_profile.crop(frame_bgr, "gold", dx_norm=dx_norm)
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

    def _recognize_level(self, frame_bgr: np.ndarray, dx_norm: float = 0.0) -> FieldObservation[int]:
        crop = self.roi_profile.crop(frame_bgr, "level", dx_norm=dx_norm)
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

    def _classify_right_panel(self, frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int) -> str:
        """Classify the right scoreboard region into 'unit_inspect', 'damage_meter', or 'scoreboard'.

        Measured structural separation across 8 PC TFT authors:
        - Unit Inspect Panel: horizontal green HP bar (max_green_row 0.48..1.00 vs 0.00 elsewhere),
          or dead-unit inspect panel (teal_slate >= 0.52 and far-right er_std >= 24.0).
        - Damage Meter: dark slate-teal panel (teal_slate 0.70..0.87) with flat far-right margin
          (x=0.982..0.997, er_std 1.5..12.8 vs >=18.6 on Augment-dimmed and >=50 on normal scoreboards).
        - Scoreboard (normal or Augment-dimmed): 7 player avatars cross x=0.982..0.997 (er_std >= 18.6).
        """
        hpbar = frame_bgr[
            int(vy + 0.335 * vh) : int(vy + 0.415 * vh),
            int(vx + 0.875 * vw) : int(vx + 0.992 * vw),
        ]
        edge_r = frame_bgr[
            int(vy + 0.280 * vh) : int(vy + 0.700 * vh),
            int(vx + 0.982 * vw) : int(vx + 0.997 * vw),
        ]
        dm_bg = frame_bgr[
            int(vy + 0.260 * vh) : int(vy + 0.720 * vh),
            int(vx + 0.905 * vw) : int(vx + 0.995 * vw),
        ]
        if hpbar.size == 0 or edge_r.size == 0 or dm_bg.size == 0:
            return "scoreboard"

        b = hpbar[:, :, 0].astype(np.int16)
        g = hpbar[:, :, 1].astype(np.int16)
        r = hpbar[:, :, 2].astype(np.int16)
        green_mask = (g > 110) & ((g - r) > 35) & ((g - b) > 20)
        max_green_row = float(np.max(np.mean(green_mask, axis=1)))

        er_gray = cv2.cvtColor(edge_r, cv2.COLOR_BGR2GRAY)
        er_std = float(np.std(er_gray))
        er_mean = float(np.mean(er_gray))

        dm_hsv = cv2.cvtColor(dm_bg, cv2.COLOR_BGR2HSV)
        teal_slate = float(
            np.mean(
                (dm_hsv[:, :, 0] >= 75)
                & (dm_hsv[:, :, 0] <= 120)
                & (dm_hsv[:, :, 2] >= 12)
                & (dm_hsv[:, :, 2] <= 58)
            )
        )

        if (max_green_row >= 0.45 and teal_slate >= 0.40) or (teal_slate >= 0.52 and er_std >= 24.0):
            return "unit_inspect"
        if er_std < 16.0 and er_mean < 45.0 and teal_slate >= 0.55:
            return "damage_meter"
        return "scoreboard"

    def _is_damage_meter_open(self, frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int) -> bool:
        return self._classify_right_panel(frame_bgr, vx, vy, vw, vh) == "damage_meter"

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

    def _ocr_hp_pill_at_cy(
        self,
        frame_bgr: np.ndarray,
        cy_norm: float,
        vx: int,
        vy: int,
        vw: int,
        vh: int,
        x1_norm: float = 0.927,
        x2_norm: float = 0.956,
        allow_right_trim: bool = False,
    ) -> tuple[Optional[int], float, str]:
        """Run fast rec-only OCR on an enlarged HP pill at normalized y-center cy_norm."""
        h, w = frame_bgr.shape[:2]
        cy = int(round(vy + cy_norm * vh))
        pill_h = max(14, int(round(0.036 * vh)))
        py1 = max(0, cy - pill_h // 2)
        py2 = min(h, py1 + pill_h)
        pill = frame_bgr[py1:py2, int(vx + x1_norm * vw) : int(vx + x2_norm * vw)]
        if pill.size == 0:
            return None, 0.0, ""

        variants: list[np.ndarray] = [
            pill,
            self._enhance_bright_text(pill),
            self._binarize_white_digits(pill),
        ]
        if allow_right_trim and pill.shape[1] >= 16:
            variants.append(pill[:, int(pill.shape[1] * 0.22) :])

        raw_parts: list[str] = []
        single_fallback: Optional[tuple[int, float, str]] = None
        for idx, variant in enumerate(variants):
            txt, conf = self._ocr_rec_fast(variant, target_h=44, pad=4)
            if txt:
                raw_parts.append(txt)
            stripped = txt.strip()
            # Reject Chinese text, multi-letter text, OR comma-formatted Damage Meter numbers (e.g. '2,63', '1,275')
            if (
                not stripped
                or "," in stripped
                or "，" in stripped
                or re.search(r"[\u4e00-\u9fff]", stripped)
                or re.search(r"[A-Za-z]{2,}", stripped)
            ):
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
                    if cand < 10 and idx < 2:
                        if single_fallback is None or conf > single_fallback[1]:
                            single_fallback = (cand, round(conf, 4), txt)
                        continue
                    return cand, round(conf, 4), txt
        if single_fallback is not None:
            return single_fallback
        return None, 0.0, " | ".join(raw_parts)

    def _ocr_hp_pill_at_row(
        self, frame_bgr: np.ndarray, k: int, vx: int, vy: int, vw: int, vh: int, allow_right_trim: bool = False
    ) -> tuple[Optional[int], float, str]:
        """Run fast rec-only OCR on discrete row k's enlarged HP pill (x=0.927..0.956)."""
        cy_norm = self.SCOREBOARD_ROW0_Y + k * self.SCOREBOARD_ROW_STEP
        return self._ocr_hp_pill_at_cy(
            frame_bgr, cy_norm, vx, vy, vw, vh, allow_right_trim=allow_right_trim
        )

    def _recognize_hp(self, frame_bgr: np.ndarray, source_id: str = "") -> FieldObservation[int]:
        """Locate local player's HP via 3-way right-panel gate + 8-row geometry + optional avatar lock."""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)

        # Auto-reset avatar lock only if source video changed (preserve HUD layout lock & dirty cache)
        if self.enable_avatar_lock and source_id and self._locked_source_id and source_id != self._locked_source_id:
            self._locked_avatar_feat = None
            self._locked_source_id = ""
            self._last_hp_row = None

        panel_mode = self._classify_right_panel(frame_bgr, vx, vy, vw, vh)

        # 0. Unit Inspect Panel Mode -> right scoreboard is completely occluded; return UNKNOWN cleanly
        if panel_mode == "unit_inspect":
            return FieldObservation(
                value=None,
                status=ObservationStatus.UNKNOWN,
                confidence=0.0,
                raw_text="unit_inspect_panel",
                reason="unit_inspect_panel_occluded",
            )

        # 1. Damage Meter Mode -> local player's HP pill sits at top of DM panel (cy=0.190 [8p], 0.210 [6-7p], 0.250 [<=5p])
        if panel_mode == "damage_meter":
            val, conf, raw_txt = None, 0.0, ""
            raw_attempts: list[str] = []
            for cy_cand, x1_cand, x2_cand in (
                (self.SCOREBOARD_ROW0_Y, 0.927, 0.956),
                (0.210, 0.927, 0.964),
                (0.250, 0.922, 0.958),
            ):
                v_c, c_c, r_c = self._ocr_hp_pill_at_cy(
                    frame_bgr, cy_cand, vx, vy, vw, vh, x1_norm=x1_cand, x2_norm=x2_cand, allow_right_trim=True
                )
                if r_c:
                    raw_attempts.append(r_c)
                if v_c is not None:
                    val, conf, raw_txt = v_c, c_c, r_c
                    break
            if val is None:
                raw_txt = " | ".join(raw_attempts)
            if val is not None:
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

    def _recognize_shop_slot(self, frame_bgr: np.ndarray, slot_idx: int, dx_norm: float = 0.0) -> ShopSlotObservation:
        slot_key = f"shop_slot_{slot_idx}"
        if slot_key not in self.roi_profile.regions:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.UNKNOWN,
                status=ObservationStatus.UNKNOWN,
                reason="roi_missing",
            )
        card = self.roi_profile.crop(frame_bgr, slot_key, dx_norm=dx_norm)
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

        # Fast-path: skip visual art matching when OCR already hit an exact high-confidence canonical name
        if matched_entry is not None and name_score >= 0.92 and ocr_conf >= 0.85:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.CHAMPION,
                status=ObservationStatus.OBSERVED,
                champion_id=matched_entry.champion_id,
                champion_name=matched_entry.name,
                cost=cost_hint or matched_entry.tier,
                confidence=round(min(1.0, 0.72 * name_score + 0.28 * ocr_conf), 4),
                ocr_text=ocr_txt,
                ocr_score=round(ocr_conf, 4),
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
            # Reset cache on source switch (even if source_id is empty -> rely on shape/non-monotonic frame_index)
            source_changed = bool(self._cache_source_id) != bool(source_id) or (
                source_id != self._cache_source_id
            )
            shape_changed = self._cache_shape != (0, 0) and self._cache_shape != (h, w)
            non_monotonic = self._cache_last_fidx >= 0 and (
                frame_index < self._cache_last_fidx or (not source_id and frame_index == self._cache_last_fidx)
            )
            if (self._cache_step > 0 and source_changed) or shape_changed or non_monotonic:
                self._clear_dirty_cache()
            self._cache_source_id = source_id
            self._cache_shape = (h, w)
            self._cache_last_fidx = frame_index
            self._cache_step += 1

        valid, scene_reason = self._check_scene_valid(frame_bgr)
        if not valid:
            if self.enable_dirty_roi_cache:
                self._clear_dirty_cache()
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
        hud_dx = self._detect_bottom_hud_dx(frame_bgr, source_id=source_id)
        if self.enable_dirty_roi_cache and abs(hud_dx - self._last_hud_dx) > 1e-4:
            for k in ("gold", "level", "shop_slot_0", "shop_slot_1", "shop_slot_2", "shop_slot_3", "shop_slot_4"):
                self._roi_thumbs.pop(k, None)
                self._roi_obs.pop(k, None)
                self._roi_step.pop(k, None)
                self._last_fresh_val.pop(k, None)
        self._last_hud_dx = hud_dx
        level_vis, gold_vis, shop_vis = self._detect_bottom_hud_state(frame_bgr, dx_norm=hud_dx)
        sub["gate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        stg_thumb = self._roi_thumb(self.roi_profile.crop(frame_bgr, "stage"), (28, 12)) if self.enable_dirty_roi_cache else None
        cached_stg = self._try_dirty_cache("stage", stg_thumb, mad_thresh=2.0, p95_thresh=10.0, max_thresh=30.0) if stg_thumb is not None else None
        if cached_stg is not None:
            stage = cached_stg  # type: ignore[assignment]
        else:
            stage = self._recognize_stage(frame_bgr)
            if stg_thumb is not None:
                self._store_dirty_cache(
                    "stage",
                    stg_thumb,
                    stage,
                    cacheable=(stage.status == ObservationStatus.OBSERVED),
                    require_stability=True,
                    fresh_val=stage.value,
                )
        sub["stage_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        hp_thumb = self._hp_dirty_thumb(frame_bgr) if self.enable_dirty_roi_cache else None
        cached_hp = self._try_dirty_cache("hp", hp_thumb, mad_thresh=2.2, p95_thresh=11.0, max_thresh=28.0) if hp_thumb is not None else None
        if cached_hp is not None:
            hp = cached_hp  # type: ignore[assignment]
        else:
            hp = self._recognize_hp(frame_bgr, source_id=source_id)
            if self.enable_dirty_roi_cache:
                # Re-anchor thumb to newly recognized row; never cache newly changed or low-conf HP on frame 1
                new_hp_thumb = self._hp_dirty_thumb(frame_bgr)
                self._store_dirty_cache(
                    "hp",
                    new_hp_thumb,
                    hp,
                    cacheable=(hp.status == ObservationStatus.OBSERVED and hp.confidence >= 0.72),
                    require_stability=True,
                    fresh_val=hp.value,
                )
        sub["hp_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if gold_vis:
            t0 = time.perf_counter()
            gld_thumb = self._roi_thumb(self.roi_profile.crop(frame_bgr, "gold", dx_norm=hud_dx), (28, 12)) if self.enable_dirty_roi_cache else None
            cached_gld = self._try_dirty_cache("gold", gld_thumb, mad_thresh=1.8, p95_thresh=9.0, max_thresh=26.0) if gld_thumb is not None else None
            if cached_gld is not None:
                gold = cached_gld  # type: ignore[assignment]
            else:
                gold = self._recognize_gold(frame_bgr, dx_norm=hud_dx)
                if gld_thumb is not None:
                    self._store_dirty_cache(
                        "gold",
                        gld_thumb,
                        gold,
                        cacheable=(gold.status == ObservationStatus.OBSERVED and gold.confidence >= 0.72),
                        require_stability=True,
                        fresh_val=gold.value,
                    )
            sub["gold_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            sub["gold_ms"] = 0.0
            gold = FieldObservation(status=ObservationStatus.UNKNOWN, reason="gold_hud_hidden")
            if self.enable_dirty_roi_cache:
                self._store_dirty_cache("gold", np.zeros((1, 1), np.uint8), gold, cacheable=False)

        if level_vis:
            t0 = time.perf_counter()
            lvl_thumb = self._roi_thumb(self.roi_profile.crop(frame_bgr, "level", dx_norm=hud_dx), (28, 12)) if self.enable_dirty_roi_cache else None
            cached_lvl = self._try_dirty_cache("level", lvl_thumb, mad_thresh=1.8, p95_thresh=9.0, max_thresh=26.0) if lvl_thumb is not None else None
            if cached_lvl is not None:
                level = cached_lvl  # type: ignore[assignment]
            else:
                level = self._recognize_level(frame_bgr, dx_norm=hud_dx)
                if lvl_thumb is not None:
                    self._store_dirty_cache(
                        "level",
                        lvl_thumb,
                        level,
                        cacheable=(level.status == ObservationStatus.OBSERVED),
                        require_stability=True,
                        fresh_val=level.value,
                    )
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
                    self._roi_thumb(self.roi_profile.crop(frame_bgr, skey, dx_norm=hud_dx), (36, 22))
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
                    slot_obs = self._recognize_shop_slot(frame_bgr, i, dx_norm=hud_dx)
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
