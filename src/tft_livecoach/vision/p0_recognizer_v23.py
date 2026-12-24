"""Phase 1 P0 Visual Recognizer (v2): Stage, Gold, Level, HP, and 5 Shop Champion Slots.

Calibrated on real TFT Set 19 CN PC 16:9 HUD (standalone client / Patch 18.6+).
v2 structural upgrades (general HUD invariants, zero author-specific heuristics):
- Decoupled bottom-bar visibility gate (for Level & Gold) from shop-cards visibility gate
  (so Level 10 grayed-out Buy-XP, 0-gold, free rerolls, and mid-sell drags all work cleanly).
- Horizontal gold pill-rim detector for Player HP across ranks 1..8 (y=0.155..0.785), immune
  to yellow/gold opponent Little Legend avatars.
- Stage 1-x PvE shifted header fallback (`x=0.445..0.525`) + digit-focused Level 3 (`3级`) fix.
- Zero DBNet (use_det=False rec-only fast path) -> deterministic CPU latency well under 500ms.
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
    """Pure-vision P0 recognizer for TFT PC Set 19 16:9 frames (zero DBNet fast path)."""

    def __init__(
        self,
        roi_profile: ROIProfile,
        catalog: TFTCatalog,
        ocr_threads: int = 2,
    ) -> None:
        self.roi_profile = roi_profile
        self.catalog = catalog
        self.ocr = RapidOCR(
            intra_op_num_threads=ocr_threads,
            inter_op_num_threads=1,
        )
        self.art_matcher = _VisualArtMatcher(catalog)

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
        """Direct rec-only OCR (~12-22ms on CPU, deterministic upper bound)."""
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
        """Fast (~1ms) color-invariant HUD gate returning (level_bar_visible, gold_visible, shop_cards_visible).

        Handles ALL Set 19 states cleanly without relying on Buy-XP/Refresh button colors:
        - Normal shop (any gold 0..200, any level 1..10 including grayed Lv10, free rerolls).
        - Mid-sell drag (`以X金币出售`): level & gold visible, shop_cards hidden.
        - Cashout / special modal over shop center: level visible, gold/shop_cards hidden.
        - Augment 3-choose-1, Item Armory, Carousel, Loading/Cutscene: all hidden.
        """
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)

        # 1. Level + shop-odds header strip (x=0.142..0.440, y=0.812..0.848)
        lvl_bar = frame_bgr[
            int(vy + 0.812 * vh) : int(vy + 0.848 * vh),
            int(vx + 0.142 * vw) : int(vx + 0.440 * vw),
        ]
        # Top thin bright gold/teal frame border directly above level bar (y=0.807..0.816)
        top_border = frame_bgr[
            int(vy + 0.807 * vh) : int(vy + 0.816 * vh),
            int(vx + 0.142 * vw) : int(vx + 0.440 * vw),
        ]
        # Bottom dark shop container background (x=0.142..0.770, y=0.855..0.992)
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
        # Check crisp horizontal gradient along top border of the HUD bar (present whenever bottom HUD is open)
        top_gray = cv2.cvtColor(top_border, cv2.COLOR_BGR2GRAY).astype(np.float32)
        horiz_edge = float(np.mean(np.max(top_gray, axis=0) - np.min(top_gray, axis=0)))

        bar_p98 = float(np.percentile(lvl_gray, 98))
        level_bar_visible = (bar_mean < 68.0) and (bar_dark_frac > 0.60) and (bar_p98 > 75.0) and (horiz_edge > 12.0)

        if not level_bar_visible:
            return False, False, False

        # 2. Gold pill check: detect if a center modal (like Heartsteel cashout popup) covers the gold pill
        gold_gray = cv2.cvtColor(gold_pill, cv2.COLOR_BGR2GRAY)
        gold_dark_frac = float(np.mean(gold_gray < 75))
        gold_visible = gold_dark_frac > 0.50

        # 3. Shop cards visibility: check left Buy-XP / Refresh button block (`x=0.145..0.242, y=0.860..0.990`)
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
        # Secondary positions: slightly wider PvP box, plus Stage 1-x PvE shifted right (`x=0.418..0.466`)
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
        # Adaptive threshold handles both normal and dimmed frames (e.g. gold=0)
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
                txt.replace("O", "0")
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

    def _recognize_hp(self, frame_bgr: np.ndarray) -> FieldObservation[int]:
        """Locate the local player's enlarged gold-bordered HP pill across ranks 1..8 (y=0.155..0.785)."""
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)

        y_top = int(vy + 0.155 * vh)
        y_bot = int(vy + 0.785 * vh)
        bracket_col = frame_bgr[y_top:y_bot, int(vx + 0.917 * vw) : int(vx + 0.956 * vw)]
        ring_col = frame_bgr[y_top:y_bot, int(vx + 0.953 * vw) : int(vx + 0.996 * vw)]
        pill_col = frame_bgr[y_top:y_bot, int(vx + 0.927 * vw) : int(vx + 0.956 * vw)]

        if pill_col.size == 0 or bracket_col.size == 0 or ring_col.size == 0:
            return FieldObservation(status=ObservationStatus.UNKNOWN, reason="hp_region_empty")

        def _gold_prof(col_bgr: np.ndarray, win_h: int) -> np.ndarray:
            hsv = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2HSV)
            v_max = max(float(np.percentile(hsv[:, :, 2], 98)), 60.0)
            v_norm = np.clip(hsv[:, :, 2].astype(np.float32) * (220.0 / v_max), 0, 255)
            mask = (
                (hsv[:, :, 0] >= 14)
                & (hsv[:, :, 0] <= 34)
                & (hsv[:, :, 1] >= 70)
                & (v_norm >= 105)
            )
            return np.convolve(np.mean(mask, axis=1).astype(np.float32), np.ones(win_h, dtype=np.float32) / win_h, mode="same")

        pill_h = max(14, int(round(0.036 * vh)))
        win_br = max(14, int(round(0.044 * vh)))
        win_ring = max(16, int(round(0.068 * vh)))
        pill_gray = cv2.cvtColor(pill_col, cv2.COLOR_BGR2GRAY)
        dark_prof = np.convolve((pill_gray < 80).mean(axis=1).astype(np.float32), np.ones(pill_h, dtype=np.float32) / pill_h, mode="same")

        # Require BOTH gold border/ring AND dark pill interior
        score_prof = (1.5 * _gold_prof(bracket_col, win_br) + 0.8 * _gold_prof(ring_col, win_ring)) * np.clip(dark_prof, 0.0, 1.0)

        min_sep = max(18, int(round(0.055 * vh)))
        candidates: list[tuple[str, int, int]] = []
        work = score_prof.copy()
        for k in range(2):
            cy = int(np.argmax(work))
            if float(work[cy]) < 0.02:
                break
            py1 = max(0, cy - pill_h // 2)
            py2 = min(pill_col.shape[0], py1 + pill_h)
            candidates.append((f"gold{k}_y{py1}", py1, py2))
            work[max(0, cy - min_sep) : min(len(work), cy + min_sep)] = 0.0

        r0_y1 = max(0, int(round(0.017 * vh)))
        r0_y2 = min(pill_col.shape[0], r0_y1 + pill_h)
        if all(abs(c[1] - r0_y1) > pill_h // 2 for c in candidates):
            candidates.append(("pinned_top", r0_y1, r0_y2))

        raw_texts: list[str] = []
        for tag, py1, py2 in candidates:
            pill = pill_col[py1:py2, :]
            if pill.size == 0:
                continue
            pill_dark = float(np.mean(cv2.cvtColor(pill, cv2.COLOR_BGR2GRAY) < 95))
            if pill_dark < 0.38:
                continue
            for variant in (pill, self._enhance_bright_text(pill), self._binarize_white_digits(pill)):
                txt, conf = self._ocr_rec_fast(variant, target_h=44, pad=4)
                if txt:
                    raw_texts.append(f"{tag}:{txt}")
                stripped = txt.strip()
                # Reject any Chinese chars or multi-letter words (e.g. opponent username "Qwer"/"Ower")
                if not stripped or re.search(r"[\u4e00-\u9fff]", stripped):
                    continue
                if re.search(r"[A-Za-z]{2,}", stripped):
                    continue
                cleaned = (
                    stripped.replace("O", "0")
                    .replace("o", "0")
                    .replace("I", "1")
                    .replace("l", "1")
                )
                nums = re.findall(r"\d{1,3}", cleaned)
                if nums and conf >= 0.65:
                    cand = int(nums[-1])
                    if 0 <= cand <= 130:
                        return FieldObservation(
                            value=cand,
                            status=ObservationStatus.OBSERVED,
                            confidence=round(conf, 4),
                            raw_text=f"{tag}:{txt}",
                        )

        return FieldObservation(
            value=None,
            status=ObservationStatus.UNKNOWN,
            confidence=0.0,
            raw_text=" | ".join(raw_texts),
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

        # 1. Empty / bought slot check (< 1ms)
        gray = cv2.cvtColor(art_crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(art_crop, cv2.COLOR_BGR2HSV)
        mean_v = float(np.mean(gray))
        std_v = float(np.std(gray))
        mean_s = float(np.mean(hsv[:, :, 1]))
        edges = cv2.Canny(gray, 50, 140)
        edge_density = float(np.mean(edges > 0))

        if mean_v < 30.0 and std_v < 18.0 and edge_density < 0.03:
            return ShopSlotObservation(
                slot_index=slot_idx,
                state=ShopSlotState.EMPTY_OR_BOUGHT,
                status=ObservationStatus.OBSERVED,
                confidence=0.94,
                reason=f"dark_empty_slot(v={mean_v:.1f},std={std_v:.1f})",
            )

        # 2. Primary signal: fast rec-only Chinese champion name OCR (~15ms)
        name_gray_p95 = float(np.percentile(cv2.cvtColor(name_crop, cv2.COLOR_BGR2GRAY), 95))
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

        # 3. Secondary visual signal: Data Dragon splash descriptor matching (< 1ms)
        vis_entry, vis_score = self.art_matcher.match(art_crop, cost_hint=cost_hint)

        # Visual-OCR agreement rescue for 2-char stroke lookalikes (e.g. 琴提 -> 瑟提, 芮· -> 芮尔)
        if matched_entry is None and ocr_txt and vis_entry is not None and vis_score >= 0.66:
            # Check if OCR text shares at least 1 character with the visually matched champion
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

        name_mean = float(np.mean(cv2.cvtColor(name_crop, cv2.COLOR_BGR2GRAY)))
        if not ocr_txt and name_mean < 32.0 and mean_s < 45.0:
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
        stage = self._recognize_stage(frame_bgr)
        sub["stage_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        hp = self._recognize_hp(frame_bgr)
        sub["hp_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if gold_vis:
            t0 = time.perf_counter()
            gold = self._recognize_gold(frame_bgr)
            sub["gold_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            sub["gold_ms"] = 0.0
            gold = FieldObservation(status=ObservationStatus.UNKNOWN, reason="gold_hud_hidden")

        if level_vis:
            t0 = time.perf_counter()
            level = self._recognize_level(frame_bgr)
            sub["level_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            sub["level_ms"] = 0.0
            level = FieldObservation(status=ObservationStatus.UNKNOWN, reason="level_hud_hidden")

        if shop_vis:
            t0 = time.perf_counter()
            shop = [self._recognize_shop_slot(frame_bgr, i) for i in range(5)]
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
