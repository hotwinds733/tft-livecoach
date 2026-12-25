"""Phase 2 P2 Visual Recognizer: Board (4x7 hexes), Bench (9 slots), Star Level, Equipped Items, & Prep/Combat Gate.

Grounded strictly in real CN PC TFT Set 19 (16:9) pixels:
- Prep vs Combat phase detection via enemy red HP bars (`bh ~ 2-4px`, `H in [0..10, 170..179]`)
  so combat chaos NEVER overwrites confirmed preparation rosters (Codex Decision #4).
- Friendly unit detection via calibrated emerald-green HP bars (`H in [52..75]`, dark top rim).
- Star level (`1*` bronze chevron, `2*` silver diamond, `3*` gold diamond) directly left of HP bar.
- Equipped item ownership (`0..3` square icons directly BELOW the unit's mana bar), classified
  via `P1Recognizer`'s item classifier (`ONNX + LAB`).
- Optional Right-Side Unit Inspect Panel reader (`OBSERVED` champion name when user clicks a unit).
- Normalized 3D sprite appearance descriptor below each HP bar for multi-frame tracking.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field
from rapidocr_onnxruntime import RapidOCR

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import ObservationStatus
from tft_livecoach.vision.p1_recognizer import P1Recognizer, _ONNXIconModel


class EquippedItemObservation(BaseModel):
    """Single equipped item (0..2) detected directly below a unit's mana bar."""

    slot_index: int = Field(ge=0, le=2)
    status: ObservationStatus = ObservationStatus.UNKNOWN
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    border_score: float = 0.0


class UnitObservation(BaseModel):
    """Single detected friendly unit on the 4x7 board or 9-slot bench."""

    unit_uid: str = ""
    zone: Literal["board", "bench"]
    hex_row: Optional[int] = Field(default=None, ge=0, le=3)
    hex_col: Optional[int] = Field(default=None, ge=0, le=6)
    bench_slot: Optional[int] = Field(default=None, ge=0, le=8)

    cx_norm: float
    cy_norm: float
    star_level: int = Field(default=1, ge=0, le=3)
    star_status: ObservationStatus = ObservationStatus.OBSERVED

    champion_id: Optional[str] = None
    champion_name: Optional[str] = None
    identity_status: ObservationStatus = ObservationStatus.UNKNOWN
    identity_source: str = "unidentified_3d_sprite"
    identity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    equipped_items: list[EquippedItemObservation] = Field(default_factory=list)
    appearance_feat: list[float] = Field(default_factory=list, exclude=True)
    top_candidates: list[tuple[str, float]] = Field(default_factory=list, exclude=True)


class UnitInspectObservation(BaseModel):
    """Right-side Unit Inspect panel reading when player clicks a unit."""

    panel_open: bool = False
    champion_id: Optional[str] = None
    champion_name: Optional[str] = None
    star_level: Optional[int] = None
    confidence: float = 0.0
    raw_text: str = ""


class EnemyUnitObservation(BaseModel):
    """Single visible opponent unit detected via red HP bar (scouting or combat)."""

    cx_norm: float
    cy_norm: float
    side: Literal["left", "center", "right"] = "center"
    depth: Literal["front", "back"] = "front"


class OpponentScoutSummary(BaseModel):
    """Pure-vision summary of visible opponent board distribution (strictly causal)."""

    observed_at_ts: float
    source: Literal["scout_board", "combat_snapshot"] = "combat_snapshot"
    total_enemies: int = 0
    left_count: int = 0
    center_count: int = 0
    right_count: int = 0
    back_left_count: int = 0
    back_right_count: int = 0
    heavy_side: Literal["left", "right", "balanced"] = "balanced"


class P2BoardObservation(BaseModel):
    """Single-frame P2 board & bench perception output."""

    frame_index: int
    timestamp_sec: float
    source_id: str = ""
    frame_width: int = 0
    frame_height: int = 0

    phase: Literal["prep", "combat", "unknown"] = "unknown"
    enemy_unit_count: int = 0
    enemy_units: list[EnemyUnitObservation] = Field(default_factory=list)
    scout_summary: Optional[OpponentScoutSummary] = None
    board_units: list[UnitObservation] = Field(default_factory=list)
    bench_units: list[UnitObservation] = Field(default_factory=list)
    unit_inspect: UnitInspectObservation = Field(default_factory=UnitInspectObservation)

    confirmed_at_ts: Optional[float] = None
    roster_status: ObservationStatus = ObservationStatus.OBSERVED
    roster_source: str = "single_frame_prep"
    warnings: list[str] = Field(default_factory=list)

    latency_ms: float = 0.0
    sub_latencies_ms: dict[str, float] = Field(default_factory=dict)


class P2BoardRecognizer:
    """Pure-vision P2 recognizer for CN PC TFT Set 19 16:9 boards and benches."""

    # Calibrated 4x7 perspective hex grid (HP-bar centers in normalized 16:9 viewport)
    ROW_Y_BAR = (0.345, 0.405, 0.470, 0.540)
    ROW_X_START = (0.295, 0.318, 0.268, 0.285)
    ROW_X_STEP = (0.068, 0.071, 0.075, 0.079)

    BENCH_Y_MIN = 0.620
    BENCH_X0 = 0.205
    BENCH_STEP = 0.0645

    def __init__(
        self,
        roi_profile: ROIProfile,
        catalog: TFTCatalog,
        p1_recognizer: Optional[P1Recognizer] = None,
        ocr: Optional[RapidOCR] = None,
        models_dir: str | Path = "models/p2",
        ocr_threads: int = 2,
    ) -> None:
        self.roi_profile = roi_profile
        self.catalog = catalog
        self.p1_recognizer = p1_recognizer
        self.models_dir = Path(models_dir)
        self.ocr = ocr or (p1_recognizer.ocr if p1_recognizer is not None else RapidOCR(
            intra_op_num_threads=ocr_threads, inter_op_num_threads=1
        ))
        self.unit_3d_onnx = _ONNXIconModel(
            self.models_dir / "p2_unit_3d.onnx",
            self.models_dir / "p2_unit_3d_labels.json",
            input_size=112,
            threads=ocr_threads,
        )

    @staticmethod
    def crop_3d_sprite(
        frame_bgr: np.ndarray, cx_n: float, cy_n: float, vw: int, vh: int, vx: int = 0, vy: int = 0
    ) -> Optional[np.ndarray]:
        """Crop centered 3D champion body patch (head to feet) directly below the unit's HP bar."""
        fh, fw = frame_bgr.shape[:2]
        half_w = int(round(0.034 * vw))
        cx = vx + int(round(cx_n * vw))
        cy = vy + int(round(cy_n * vh))
        x1 = max(0, cx - half_w)
        x2 = min(fw, cx + half_w)
        y1 = max(0, cy + int(round(0.004 * vh)))
        y2 = min(fh, cy + int(round(0.114 * vh)))
        if (x2 - x1) < 20 or (y2 - y1) < 24:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def apply_trait_prior(
        self,
        candidates: list[tuple[str, float]],
        active_traits: Optional[set[str]],
    ) -> tuple[list[tuple[str, float]], bool]:
        """Soft Bayesian reranking of Top-K 3D visual candidates against P1 observed board traits."""
        if not candidates or not active_traits or not self.catalog.champion_traits:
            return candidates, False
        boosted: list[tuple[str, float, int]] = []
        any_hit = False
        for cid, prob in candidates:
            tr = self.catalog.get_champion_traits(cid)
            overlap = sum(1 for t in tr if t in active_traits)
            if overlap >= 2:
                mult = 3.2
                any_hit = True
            elif overlap == 1:
                mult = 2.2
                any_hit = True
            else:
                mult = 0.70
            boosted.append((cid, prob * mult, overlap))
        if not any_hit:
            return candidates, False
        total = sum(w for _, w, _ in boosted) + 1e-8
        reranked = sorted([(cid, round(w / total, 4)) for cid, w, _ in boosted], key=lambda x: -x[1])
        return reranked, True

    def recognize(
        self,
        frame_bgr: np.ndarray,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        source_id: str = "",
        augment_modal_open: bool = False,
        extract_appearance: bool = True,
        active_traits: Optional[set[str]] = None,
    ) -> P2BoardObservation:
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)
        sub_ms: dict[str, float] = {}

        if augment_modal_open:
            return P2BoardObservation(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                source_id=source_id,
                frame_width=w,
                frame_height=h,
                phase="unknown",
                roster_status=ObservationStatus.UNKNOWN,
                roster_source="occluded_by_augment_modal",
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        # 1. Detect enemy red HP bars -> Prep vs Combat gate (<1.5ms)
        t0 = time.perf_counter()
        enemy_bars = self._find_enemy_bars(frame_bgr, vx, vy, vw, vh)
        phase: Literal["prep", "combat", "unknown"] = "combat" if len(enemy_bars) >= 1 else "prep"
        sub_ms["phase_gate"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Detect friendly green HP bars on board + bench (<2ms)
        t0 = time.perf_counter()
        ally_bars = self._find_ally_bars(frame_bgr, vx, vy, vw, vh)
        sub_ms["ally_bars"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # 3. Star level, hex/bench mapping, equipped items, 3D ONNX classification, and sprite appearance
        t0 = time.perf_counter()
        board_units: list[UnitObservation] = []
        bench_units: list[UnitObservation] = []

        for idx, (gx, gy, bw, bh) in enumerate(ally_bars):
            cx_n = (gx + bw * 0.5 - vx) / max(vw, 1)
            cy_n = (gy + bh * 0.5 - vy) / max(vh, 1)
            zone, a, b = self._map_position(cx_n, cy_n)
            star, star_status = self._classify_star(frame_bgr, gx, gy, bw, bh, vw, vh)
            equipped = self._detect_equipped_items(frame_bgr, gx, gy, bw, bh, vw, vh)
            feat = self._extract_sprite_feat(frame_bgr, gx, gy, bw, bh, vh) if extract_appearance else []

            champ_id: Optional[str] = None
            champ_name: Optional[str] = None
            id_status = ObservationStatus.UNKNOWN
            id_source = "unidentified_3d_sprite"
            id_conf = 0.0
            top_cands: list[tuple[str, float]] = []
            if self.unit_3d_onnx.available and phase == "prep":
                sprite = self.crop_3d_sprite(frame_bgr, cx_n, cy_n, vw, vh, vx, vy)
                if sprite is not None:
                    top_cands = self.unit_3d_onnx.predict_topk(sprite, k=5)
                    used_prior = False
                    eval_cands = top_cands
                    if zone == "board" and active_traits:
                        eval_cands, used_prior = self.apply_trait_prior(top_cands, active_traits)
                    if eval_cands:
                        pred_cid, p1_prob = eval_cands[0]
                        p2_prob = eval_cands[1][1] if len(eval_cands) > 1 else 0.0
                        ratio = p1_prob / max(p2_prob, 1e-6)
                        min_p = 0.48 if used_prior else 0.45
                        if pred_cid in self.catalog.champions and p1_prob >= min_p and ratio >= 3.0:
                            champ_id = pred_cid
                            champ_name = self.catalog.champions[pred_cid].name
                            id_status = ObservationStatus.OBSERVED if p1_prob >= 0.60 else ObservationStatus.INFERRED
                            id_source = "p2_3d_trait_prior" if used_prior else "p2_unit_3d_onnx"
                            id_conf = p1_prob

            unit = UnitObservation(
                unit_uid=f"u_{frame_index}_{idx}",
                zone=zone,
                hex_row=a if zone == "board" else None,
                hex_col=b if zone == "board" else None,
                bench_slot=a if zone == "bench" else None,
                cx_norm=round(cx_n, 4),
                cy_norm=round(cy_n, 4),
                star_level=star,
                star_status=star_status,
                champion_id=champ_id,
                champion_name=champ_name,
                identity_status=id_status,
                identity_source=id_source,
                identity_confidence=id_conf,
                equipped_items=equipped,
                appearance_feat=feat,
                top_candidates=top_cands,
            )
            if zone == "board":
                board_units.append(unit)
            else:
                bench_units.append(unit)

        # Resolve rare duplicate bench slot assignment cleanly by x-order
        bench_units.sort(key=lambda u: u.cx_norm)
        board_units.sort(key=lambda u: (u.hex_row or 0, u.hex_col or 0))
        sub_ms["units_detail"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # 4. Check right-side Unit Inspect panel (<0.3ms gate; OCR only when open!)
        t0 = time.perf_counter()
        unit_inspect = self._read_unit_inspect(frame_bgr, vx, vy, vw, vh)
        sub_ms["unit_inspect"] = round((time.perf_counter() - t0) * 1000.0, 2)

        enemy_units: list[EnemyUnitObservation] = []
        for gx, gy, bw, bh in enemy_bars:
            ecx = (gx + bw * 0.5 - vx) / max(vw, 1)
            ecy = (gy + bh * 0.5 - vy) / max(vh, 1)
            side: Literal["left", "center", "right"] = "left" if ecx < 0.44 else ("right" if ecx > 0.56 else "center")
            # Enemy upper half: backline sits above y~0.255, frontline below
            depth: Literal["front", "back"] = "back" if ecy < 0.255 else "front"
            enemy_units.append(
                EnemyUnitObservation(cx_norm=round(ecx, 4), cy_norm=round(ecy, 4), side=side, depth=depth)
            )

        scout_summary: Optional[OpponentScoutSummary] = None
        if len(enemy_units) >= 2:
            l_cnt = sum(1 for e in enemy_units if e.side == "left")
            c_cnt = sum(1 for e in enemy_units if e.side == "center")
            r_cnt = sum(1 for e in enemy_units if e.side == "right")
            bl_cnt = sum(1 for e in enemy_units if e.side == "left" and e.depth == "back")
            br_cnt = sum(1 for e in enemy_units if e.side == "right" and e.depth == "back")
            heavy: Literal["left", "right", "balanced"] = (
                "left" if (l_cnt >= r_cnt + 2 or (l_cnt > r_cnt and bl_cnt > br_cnt))
                else ("right" if (r_cnt >= l_cnt + 2 or (r_cnt > l_cnt and br_cnt > bl_cnt)) else "balanced")
            )
            scout_src: Literal["scout_board", "combat_snapshot"] = (
                "scout_board" if len(board_units) == 0 else "combat_snapshot"
            )
            scout_summary = OpponentScoutSummary(
                observed_at_ts=timestamp_sec,
                source=scout_src,
                total_enemies=len(enemy_units),
                left_count=l_cnt,
                center_count=c_cnt,
                right_count=r_cnt,
                back_left_count=bl_cnt,
                back_right_count=br_cnt,
                heavy_side=heavy,
            )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return P2BoardObservation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            source_id=source_id,
            frame_width=w,
            frame_height=h,
            phase=phase,
            enemy_unit_count=len(enemy_bars),
            enemy_units=enemy_units,
            scout_summary=scout_summary,
            board_units=board_units,
            bench_units=bench_units,
            unit_inspect=unit_inspect,
            confirmed_at_ts=timestamp_sec if phase == "prep" else None,
            roster_status=ObservationStatus.OBSERVED if phase == "prep" else ObservationStatus.INFERRED,
            roster_source="prep_frame" if phase == "prep" else "combat_frame_unconfirmed",
            latency_ms=total_ms,
            sub_latencies_ms=sub_ms,
        )

    @staticmethod
    def _find_ally_bars(
        frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int
    ) -> list[tuple[int, int, int, int]]:
        x0, x1 = vx + int(0.14 * vw), vx + int(0.84 * vw)
        y0, y1 = vy + int(0.24 * vh), vy + int(0.75 * vh)
        sub = frame_bgr[y0:y1, x0:x1]
        if sub.size == 0:
            return []
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = (
            (hsv[:, :, 0] >= 52)
            & (hsv[:, :, 0] <= 75)
            & (hsv[:, :, 1] >= 115)
            & (hsv[:, :, 2] >= 105)
        ).astype(np.uint8) * 255
        k_w = max(5, int(round(0.0055 * vw)) | 1)
        mc = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)))
        num, _, stats, _ = cv2.connectedComponentsWithStats(mc, connectivity=8)
        bars: list[tuple[int, int, int, int]] = []
        fh, fw = frame_bgr.shape[:2]
        for i in range(1, num):
            bx, by, bw, bh, area = stats[i]
            bw_n, bh_n = bw / max(vw, 1), bh / max(vh, 1)
            if 0.026 <= bw_n <= 0.046 and 0.0028 <= bh_n <= 0.011 and area / max(bw * bh, 1) >= 0.40:
                gx, gy = int(bx + x0), int(by + y0)
                top = frame_bgr[max(0, gy - 2) : gy, gx : min(fw, gx + bw)]
                if top.size and float((cv2.cvtColor(top, cv2.COLOR_BGR2GRAY) < 90).mean()) >= 0.45:
                    bars.append((gx, gy, int(bw), int(bh)))
        return sorted(bars, key=lambda b: (b[1], b[0]))

    @staticmethod
    def _find_enemy_bars(
        frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int
    ) -> list[tuple[int, int, int, int]]:
        x0, x1 = vx + int(0.18 * vw), vx + int(0.82 * vw)
        y0, y1 = vy + int(0.08 * vh), vy + int(0.65 * vh)
        sub = frame_bgr[y0:y1, x0:x1]
        if sub.size == 0:
            return []
        b = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        r = sub[:, :, 2].astype(np.int16)
        rm = ((r - g >= 50) & (r - b >= 50) & (r >= 110)).astype(np.uint8) * 255
        k_w = max(5, int(round(0.0055 * vw)) | 1)
        rc = cv2.morphologyEx(rm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)))
        num, _, stats, _ = cv2.connectedComponentsWithStats(rc, connectivity=8)
        bars: list[tuple[int, int, int, int]] = []
        fh, fw = frame_bgr.shape[:2]
        for i in range(1, num):
            bx, by, bw, bh, area = stats[i]
            bw_n, bh_n = bw / max(vw, 1), bh / max(vh, 1)
            if (
                0.012 <= bw_n <= 0.045
                and 0.0022 <= bh_n <= 0.009
                and bw / max(bh, 1) >= 3.5
                and area / max(bw * bh, 1) >= 0.45
            ):
                gx, gy = int(bx + x0), int(by + y0)
                top = frame_bgr[max(0, gy - 2) : gy, gx : min(fw, gx + bw)]
                bot = frame_bgr[min(fh - 1, gy + bh) : min(fh, gy + bh + 2), gx : min(fw, gx + bw)]
                if (
                    top.size
                    and bot.size
                    and float((cv2.cvtColor(top, cv2.COLOR_BGR2GRAY) < 80).mean()) >= 0.55
                    and float((cv2.cvtColor(bot, cv2.COLOR_BGR2GRAY) < 85).mean()) >= 0.40
                ):
                    bars.append((gx, gy, int(bw), int(bh)))
        return bars

    @classmethod
    def _map_position(cls, cx_n: float, cy_n: float) -> tuple[Literal["board", "bench"], int, Optional[int]]:
        if cy_n >= cls.BENCH_Y_MIN:
            slot = int(round((cx_n - cls.BENCH_X0) / cls.BENCH_STEP))
            return ("bench", max(0, min(8, slot)), None)
        row = int(np.argmin([abs(cy_n - ry) for ry in cls.ROW_Y_BAR]))
        col = int(round((cx_n - cls.ROW_X_START[row]) / cls.ROW_X_STEP[row]))
        return ("board", row, max(0, min(6, col)))

    @staticmethod
    def _classify_star(
        frame_bgr: np.ndarray, gx: int, gy: int, bw: int, bh: int, vw: int, vh: int
    ) -> tuple[int, ObservationStatus]:
        fh, fw = frame_bgr.shape[:2]
        ox1, ox2 = max(0, gx - int(round(0.0110 * vw))), max(1, gx - 1)
        oy1, oy2 = max(0, gy - int(round(0.0075 * vh))), min(fh, gy + bh + int(round(0.0075 * vh)))
        outer = frame_bgr[oy1:oy2, ox1:ox2]
        if outer.size == 0:
            return 0, ObservationStatus.UNKNOWN
        ohsv = cv2.cvtColor(outer, cv2.COLOR_BGR2HSV)
        silver = float(((ohsv[:, :, 1] < 65) & (ohsv[:, :, 2] > 165)).mean())
        gold = float(
            ((ohsv[:, :, 0] >= 16) & (ohsv[:, :, 0] <= 34) & (ohsv[:, :, 1] > 110) & (ohsv[:, :, 2] > 175)).mean()
        )

        ix1, ix2 = max(0, gx - int(round(0.0080 * vw))), max(1, gx - 1)
        iy1, iy2 = max(0, gy - 1), min(fh, gy + bh + 2)
        inner = frame_bgr[iy1:iy2, ix1:ix2]
        if inner.size == 0:
            return 0, ObservationStatus.UNKNOWN
        ihsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        bronze = float(
            (
                (ihsv[:, :, 0] >= 5)
                & (ihsv[:, :, 0] <= 26)
                & (ihsv[:, :, 1] > 55)
                & (ihsv[:, :, 2] >= 70)
                & (ihsv[:, :, 2] <= 195)
            ).mean()
        )
        inner_bright = float((ihsv[:, :, 2] > 100).mean())

        if gold >= 0.14:
            return 3, ObservationStatus.OBSERVED
        if silver >= 0.095:
            return 2, ObservationStatus.OBSERVED
        if bronze >= 0.06 or inner_bright >= 0.15:
            return 1, ObservationStatus.OBSERVED
        return 0, ObservationStatus.UNKNOWN

    def _detect_equipped_items(
        self, frame_bgr: np.ndarray, gx: int, gy: int, bw: int, bh: int, vw: int, vh: int
    ) -> list[EquippedItemObservation]:
        fh, fw = frame_bgr.shape[:2]
        iy1 = gy + bh + int(round(0.0080 * vh))
        ih = max(10, int(round(0.0195 * vh)))
        iw = max(10, int(round(0.0110 * vw)))
        pitch = max(11, int(round(0.0120 * vw)))
        items: list[EquippedItemObservation] = []

        for k in range(3):
            ix1 = gx + k * pitch - 1
            ix2 = ix1 + iw
            iy2 = iy1 + ih
            if ix1 < 0 or iy1 < 0 or ix2 > fw or iy2 > fh:
                break
            b_top = float((cv2.cvtColor(frame_bgr[max(0, iy1 - 1) : iy1 + 1, ix1:ix2], cv2.COLOR_BGR2GRAY) < 70).mean())
            b_bot = float((cv2.cvtColor(frame_bgr[max(0, iy2 - 1) : min(fh, iy2 + 1), ix1:ix2], cv2.COLOR_BGR2GRAY) < 70).mean())
            b_left = float((cv2.cvtColor(frame_bgr[iy1:iy2, max(0, ix1 - 1) : ix1 + 1], cv2.COLOR_BGR2GRAY) < 70).mean())
            b_right = float((cv2.cvtColor(frame_bgr[iy1:iy2, max(0, ix2 - 1) : min(fw, ix2 + 1)], cv2.COLOR_BGR2GRAY) < 70).mean())
            border_score = (b_top + b_bot + b_left + b_right) / 4.0
            if border_score < 0.55:
                break

            crop = frame_bgr[iy1:iy2, ix1:ix2]
            item_id: Optional[str] = None
            item_name: Optional[str] = None
            conf = 0.0
            status = ObservationStatus.UNKNOWN
            if self.p1_recognizer is not None and crop.size > 0:
                iid, iconf, _ = self.p1_recognizer.item_clf.classify(crop)
                if iid and iid != "EMPTY" and iid in self.p1_recognizer.index.items and iconf >= 0.55:
                    item_id = iid
                    item_name = self.p1_recognizer.index.items[iid][0]
                    conf = iconf
                    status = ObservationStatus.OBSERVED
                else:
                    conf = iconf

            items.append(
                EquippedItemObservation(
                    slot_index=k,
                    status=status,
                    item_id=item_id,
                    item_name=item_name,
                    confidence=round(conf, 4),
                    border_score=round(border_score, 3),
                )
            )
        return items

    @staticmethod
    def _extract_sprite_feat(frame_bgr: np.ndarray, gx: int, gy: int, bw: int, bh: int, vh: int) -> list[float]:
        """Compact 12x12 LAB descriptor of the 3D champion body below the HP bar for cross-frame tracking."""
        fh, fw = frame_bgr.shape[:2]
        sx1 = max(0, gx - int(bw * 0.15))
        sx2 = min(fw, gx + int(bw * 1.15))
        sy1 = min(fh - 2, gy + bh + int(0.025 * vh))
        sy2 = min(fh, gy + bh + int(0.115 * vh))
        crop = frame_bgr[sy1:sy2, sx1:sx2]
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return []
        small = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 0] = (lab[:, :, 0] - lab[:, :, 0].mean()) / (lab[:, :, 0].std() + 1e-5)
        lab[:, :, 1] = (lab[:, :, 1] - 128.0) / 32.0
        lab[:, :, 2] = (lab[:, :, 2] - 128.0) / 32.0
        vec = lab.reshape(-1)
        vec = vec / (float(np.linalg.norm(vec)) + 1e-6)
        return [round(float(v), 4) for v in vec]

    def _read_unit_inspect(
        self, frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int
    ) -> UnitInspectObservation:
        """Detect right-side Unit Inspect panel (<0.3ms gate) and OCR champion name when open."""
        # Bright green wide unit-inspect HP bar at x=0.875..0.992, y=0.345..0.378
        bar = frame_bgr[
            vy + int(0.345 * vh) : vy + int(0.378 * vh),
            vx + int(0.875 * vw) : vx + int(0.992 * vw),
        ]
        if bar.size == 0:
            return UnitInspectObservation(panel_open=False)
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        green_frac = float(((hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 80) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 100)).mean())
        if green_frac < 0.30:
            return UnitInspectObservation(panel_open=False)

        # Panel is open -> OCR champion name strip at x=0.870..0.955, y=0.312..0.345
        name_crop = frame_bgr[
            vy + int(0.312 * vh) : vy + int(0.345 * vh),
            vx + int(0.870 * vw) : vx + int(0.955 * vw),
        ]
        if name_crop.size == 0:
            return UnitInspectObservation(panel_open=True)
        up = cv2.resize(name_crop, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
        res, _ = self.ocr(up, use_det=False, use_cls=False, use_rec=True)
        raw_txt = res[0][0].strip() if res else ""
        entry, score = self.catalog.match_champion_name(raw_txt, min_score=0.60)
        return UnitInspectObservation(
            panel_open=True,
            champion_id=entry.champion_id if entry else None,
            champion_name=entry.name if entry else None,
            confidence=round(score, 4),
            raw_text=raw_txt,
        )
