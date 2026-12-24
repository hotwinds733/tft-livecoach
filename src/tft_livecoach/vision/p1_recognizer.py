"""Phase 2 P1 Visual Recognizer: Item Bench (10 slots), Traits Panel (9 rows), and Augment 3-Choice Modal.

Design principles:
- Pure-vision, zero-memory-read, 100% CN PC TFT Set 19 (16:9 normalized coordinates).
- Seamless dual-backend icon classification:
  * If Colab A100-trained ONNX models exist under `models/p1/` (`p1_item_icon.onnx`,
    `p1_augment_icon.onnx`), runs fast CPU ONNX Runtime inference (<2ms/slot).
  * Otherwise runs a calibrated zero-shot Data Dragon visual matcher (badge-masked LAB
    for items, silhouette cosine for augments) so P1 works out of the box immediately.
- Strict CPU latency discipline:
  * Augment 3-choice recognizer is gated by a <0.5ms modal-open precheck (zero OCR overhead
    during normal gameplay).
  * Item slots and trait rows support per-slot/per-row Dirty-ROI caching so steady frames
    cost <5ms on CPU.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field
from rapidocr_onnxruntime import RapidOCR

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog, _clean_cn, _levenshtein
from tft_livecoach.core.schemas import ObservationStatus


# ---------------------------------------------------------------------------
# Strongly-typed P1 Observation Schemas
# ---------------------------------------------------------------------------


class ItemSlotObservation(BaseModel):
    """Single left-edge Item Bench slot (0..9) observation."""

    slot_index: int = Field(ge=0, le=9)
    state: Literal["item", "empty", "unknown"] = "unknown"
    status: ObservationStatus = ObservationStatus.UNKNOWN
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    backend: Literal["onnx", "template", "none"] = "none"
    reason: str = ""
    from_cache: bool = False


class TraitObservation(BaseModel):
    """Single left-panel Trait row (0..8) observation."""

    row_index: int = Field(ge=0, le=8)
    status: ObservationStatus = ObservationStatus.UNKNOWN
    trait_id: Optional[str] = None
    trait_name: Optional[str] = None
    count: Optional[int] = None
    active: bool = False
    tier: Literal["inactive", "bronze", "silver", "gold", "prismatic", "unique", "unknown"] = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_text: str = ""
    reason: str = ""
    from_cache: bool = False


class AugmentChoiceObservation(BaseModel):
    """Single card (0..2) inside the 2-1 / 3-2 / 4-2 Augment 3-choice modal."""

    card_index: int = Field(ge=0, le=2)
    status: ObservationStatus = ObservationStatus.UNKNOWN
    augment_id: Optional[str] = None
    augment_name: Optional[str] = None
    tier: Literal["silver", "gold", "prismatic", "unknown"] = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ocr_text: str = ""
    ocr_score: float = 0.0
    visual_match_id: Optional[str] = None
    visual_score: float = 0.0
    visual_backend: Literal["onnx", "template", "none"] = "none"
    reason: str = ""


class P1Observation(BaseModel):
    """Complete single-frame P1 perception output (items, traits, augments)."""

    frame_index: int
    timestamp_sec: float
    source_id: str = ""
    frame_width: int = 0
    frame_height: int = 0

    items: list[ItemSlotObservation] = Field(default_factory=list)
    traits: list[TraitObservation] = Field(default_factory=list)
    augment_modal_open: bool = False
    augment_modal_reason: str = ""
    augments: list[AugmentChoiceObservation] = Field(default_factory=list)

    latency_ms: float = 0.0
    sub_latencies_ms: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fuzzy Catalog Helpers for Traits & Augments (Set 19 zh_CN)
# ---------------------------------------------------------------------------


def _clean_aug_title(text: str) -> str:
    """Preserve Chinese, letters, digits, and '+' for augment matching (e.g. 新纪元+, 拥抱 II)."""
    t = text.strip().replace("＋", "+").replace("：", "").replace(":", "")
    # Normalize common OCR Roman numeral confusions at end
    t = re.sub(r"[\s·•\-_]+", "", t)
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9\+]", "", t)


def _strip_roman_suffix(name: str) -> tuple[str, str]:
    """Split trailing Roman numeral (I/II/III) or '+' from Chinese augment name."""
    s = name.strip()
    m = re.search(r"(III|II|I|\+\+?)$", s)
    if m:
        return s[: m.start()].strip(), m.group(1)
    return s, ""


class _P1CatalogIndex:
    """Fast lookup and fuzzy matching over official Data Dragon Set 19 traits, items, and augments."""

    def __init__(self, catalog: TFTCatalog) -> None:
        self.catalog = catalog
        self.ddragon_dir = catalog.ddragon_dir

        # Traits: id -> (name, icon_path)
        self.traits: dict[str, tuple[str, Optional[Path]]] = {}
        self.trait_clean_to_id: dict[str, str] = {}
        self._load_group(
            "tft-trait.json", "icons_traits", self.traits, self.trait_clean_to_id, clean_fn=_clean_cn
        )

        # Items: id -> (name, icon_path)
        self.items: dict[str, tuple[str, Optional[Path]]] = {}
        self.item_clean_to_id: dict[str, str] = {}
        self._load_group(
            "tft-item.json", "icons_items", self.items, self.item_clean_to_id, clean_fn=_clean_cn
        )

        # Augments: id -> (name, icon_path)
        self.augments: dict[str, tuple[str, Optional[Path]]] = {}
        self.aug_clean_to_ids: dict[str, list[str]] = {}
        self._load_augments()

    def _load_group(
        self,
        json_name: str,
        icon_subdir: str,
        store: dict[str, tuple[str, Optional[Path]]],
        clean_map: dict[str, str],
        clean_fn,
    ) -> None:
        fp = self.ddragon_dir / json_name
        if not fp.exists():
            return
        raw = json.loads(fp.read_text(encoding="utf-8")).get("data", {})
        icon_dir = self.ddragon_dir / icon_subdir
        for eid, info in raw.items():
            name = (info.get("name") or "").strip()
            img = (info.get("image") or {}).get("full", "")
            ip = icon_dir / img if img else None
            if ip is not None and not ip.exists():
                ip = None
            store[eid] = (name, ip)
            ck = clean_fn(name).upper()
            if ck and ck not in clean_map:
                clean_map[ck] = eid

    def _load_augments(self) -> None:
        fp = self.ddragon_dir / "tft-augments.json"
        if not fp.exists():
            return
        raw = json.loads(fp.read_text(encoding="utf-8")).get("data", {})
        icon_dir = self.ddragon_dir / "icons_augments"
        for aid, info in raw.items():
            name = (info.get("name") or "").strip()
            img = (info.get("image") or {}).get("full", "")
            ip = icon_dir / img if img else None
            if ip is not None and not ip.exists():
                ip = None
            self.augments[aid] = (name, ip)
            ck = _clean_aug_title(name).upper()
            if ck:
                self.aug_clean_to_ids.setdefault(ck, []).append(aid)

    def match_trait(self, raw_text: str, min_score: float = 0.52) -> tuple[Optional[str], Optional[str], float]:
        cleaned = _clean_cn(raw_text).upper()
        if not cleaned:
            return None, None, 0.0
        # Exact match
        if cleaned in self.trait_clean_to_id:
            tid = self.trait_clean_to_id[cleaned]
            return tid, self.traits[tid][0], 1.0

        best_id: Optional[str] = None
        best_score = 0.0
        for ck, tid in self.trait_clean_to_id.items():
            max_len = max(len(cleaned), len(ck))
            dist = _levenshtein(cleaned, ck)
            sim = 1.0 - (dist / max_len)
            if len(ck) >= 2 and ck in cleaned:
                sim = max(sim, 0.90 - 0.04 * (len(cleaned) - len(ck)))
            elif len(cleaned) >= 2 and cleaned in ck:
                sim = max(sim, len(cleaned) / len(ck) * 0.90)
            overlap = len(set(cleaned) & set(ck)) / max(len(set(ck)), 1)
            score = 0.72 * sim + 0.28 * overlap
            if score > best_score:
                best_score = score
                best_id = tid
        if best_id is not None and best_score >= min_score:
            return best_id, self.traits[best_id][0], round(min(best_score, 1.0), 4)
        return None, None, round(best_score, 4)

    def match_augment(
        self,
        raw_text: str,
        tier_hint: str = "unknown",
        min_score: float = 0.56,
    ) -> tuple[Optional[str], Optional[str], float]:
        cleaned = _clean_aug_title(raw_text).upper()
        if not cleaned:
            return None, None, 0.0

        # Normalize OCR digit confusion for trailing Roman numerals ("拥抱1" -> "拥抱I", "拥抱11" -> "拥抱II")
        norm_cands = [cleaned]
        if cleaned.endswith("111"):
            norm_cands.append(cleaned[:-3] + "III")
        elif cleaned.endswith("11"):
            norm_cands.append(cleaned[:-2] + "II")
        elif cleaned.endswith("1") and len(cleaned) >= 3:
            norm_cands.append(cleaned[:-1] + "I")
            norm_cands.append(cleaned[:-1] + "II")
        elif cleaned.endswith("2") and len(cleaned) >= 3:
            norm_cands.append(cleaned[:-1] + "II")

        tier_roman = {"silver": "I", "gold": "II", "prismatic": "III"}.get(tier_hint, "")
        if tier_roman and not re.search(r"(III|II|I|\+)$", cleaned):
            norm_cands.append(cleaned + tier_roman)

        # 1. Exact check over normalized candidates
        for cand in norm_cands:
            if cand in self.aug_clean_to_ids:
                aid = self.aug_clean_to_ids[cand][0]
                return aid, self.augments[aid][0], 0.98 if cand != cleaned else 1.0

        # 2. Fuzzy match across 346 Set 19 augments with tier-suffix tie-breaking
        q_base, q_suf = _strip_roman_suffix(cleaned)
        best_id: Optional[str] = None
        best_score = 0.0
        for ck, aids in self.aug_clean_to_ids.items():
            c_base, c_suf = _strip_roman_suffix(ck)
            # Base similarity
            max_len = max(len(q_base), len(c_base), 1)
            dist = _levenshtein(q_base, c_base)
            sim = 1.0 - (dist / max_len)
            if len(c_base) >= 2 and c_base in q_base:
                sim = max(sim, 0.90 - 0.03 * (len(q_base) - len(c_base)))
            elif len(q_base) >= 2 and q_base in c_base:
                sim = max(sim, len(q_base) / len(c_base) * 0.88)
            overlap = len(set(q_base) & set(c_base)) / max(len(set(c_base)), 1)
            score = 0.75 * sim + 0.25 * overlap

            # Suffix & tier agreement bonus/penalty
            if q_suf and c_suf:
                score += 0.06 if q_suf == c_suf else -0.05
            elif not q_suf and c_suf in ("I", "II", "III") and tier_roman:
                score += 0.05 if c_suf == tier_roman else -0.04
            elif q_suf == "+" and c_suf != "+":
                score -= 0.04
            elif not q_suf and c_suf == "+":
                score -= 0.02

            if score > best_score:
                best_score = score
                best_id = aids[0]

        if best_id is not None and best_score >= min_score:
            return best_id, self.augments[best_id][0], round(min(best_score, 1.0), 4)
        return None, None, round(best_score, 4)


# ---------------------------------------------------------------------------
# Dual-Backend Icon Classifiers (ONNX Runtime when trained, Data Dragon fallback)
# ---------------------------------------------------------------------------


class _ONNXIconModel:
    """Optional lightweight ONNX Runtime MobileNetV3 classifier exported from Colab A100."""

    def __init__(self, onnx_path: Path, labels_path: Path, input_size: int = 64, threads: int = 2) -> None:
        self.onnx_path = Path(onnx_path)
        self.labels_path = Path(labels_path)
        self.input_size = input_size
        self.session = None
        self.input_name = ""
        self.labels: list[str] = []
        self.group_to_ids: dict[str, list[str]] = {}
        if self.onnx_path.exists() and self.labels_path.exists():
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            meta = json.loads(self.labels_path.read_text(encoding="utf-8"))
            self.labels = meta["classes"] if isinstance(meta, dict) else list(meta)
            if isinstance(meta, dict):
                if "input_size" in meta:
                    self.input_size = int(meta["input_size"])
                if "group_to_ids" in meta and isinstance(meta["group_to_ids"], dict):
                    self.group_to_ids = meta["group_to_ids"]

    @property
    def available(self) -> bool:
        return self.session is not None and len(self.labels) > 0

    def predict_topk(self, crop_bgr: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        if not self.available or crop_bgr.size == 0:
            return []
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        tensor = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        logits = logits - float(np.max(logits))
        probs = np.exp(logits) / float(np.sum(np.exp(logits)) + 1e-8)
        top_idx = np.argsort(-probs)[: max(1, min(k, len(self.labels)))]
        return [(self.labels[int(i)], round(float(probs[int(i)]), 4)) for i in top_idx]

    def predict_with_margin(self, crop_bgr: np.ndarray) -> tuple[Optional[str], float, float]:
        topk = self.predict_topk(crop_bgr, k=2)
        if not topk:
            return None, 0.0, 0.0
        p1 = topk[0][1]
        p2 = topk[1][1] if len(topk) > 1 else 0.0
        ratio = p1 / max(p2, 1e-6)
        return topk[0][0], round(p1, 4), round(ratio, 2)

    def predict(self, crop_bgr: np.ndarray) -> tuple[Optional[str], float]:
        pred, p1, _ = self.predict_with_margin(crop_bgr)
        return pred, p1


class _ItemIconClassifier:
    """Classifies 2D Item Bench slots using ONNX MobileNetV3 (with LAB template fusion/fallback)."""

    def __init__(self, index: _P1CatalogIndex, models_dir: Path, threads: int = 2) -> None:
        self.index = index
        self.onnx = _ONNXIconModel(
            models_dir / "p1_item_icon.onnx",
            models_dir / "p1_item_labels.json",
            input_size=64,
            threads=threads,
        )
        self.item_ids: list[str] = []
        self.feats_full: Optional[np.ndarray] = None
        self.feats_nobadge: Optional[np.ndarray] = None
        self._build_template_index()

    @staticmethod
    def _extract_lab(img_bgr: np.ndarray, mask_top_left: bool = False) -> np.ndarray:
        r = cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA)
        inner = r[3:29, 3:29]  # 26x26 excluding dark slot frame
        lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float32)
        if mask_top_left:
            # Zero out top-left 13x13 region where consumable stack count badges ("5", "7") appear
            mask = np.ones((26, 26), dtype=bool)
            mask[:13, :13] = False
            l_vals = lab[:, :, 0][mask]
            lab[:, :, 0] = (lab[:, :, 0] - l_vals.mean()) / (l_vals.std() + 1e-5)
            lab[:, :, 1] = (lab[:, :, 1] - 128.0) / 32.0
            lab[:, :, 2] = (lab[:, :, 2] - 128.0) / 32.0
            vec = lab[mask].reshape(-1)
        else:
            lab[:, :, 0] = (lab[:, :, 0] - lab[:, :, 0].mean()) / (lab[:, :, 0].std() + 1e-5)
            lab[:, :, 1] = (lab[:, :, 1] - 128.0) / 32.0
            lab[:, :, 2] = (lab[:, :, 2] - 128.0) / 32.0
            vec = lab.reshape(-1)
        return vec / (np.linalg.norm(vec) + 1e-6)

    def _build_template_index(self) -> None:
        ids, vf, vn = [], [], []
        for iid, (_, ip) in self.index.items.items():
            if ip is None or not ip.exists():
                continue
            im = cv2.imread(str(ip))
            if im is None:
                continue
            ids.append(iid)
            vf.append(self._extract_lab(im, mask_top_left=False))
            vn.append(self._extract_lab(im, mask_top_left=True))
        self.item_ids = ids
        if vf:
            self.feats_full = np.stack(vf, axis=0)
            self.feats_nobadge = np.stack(vn, axis=0)

    @staticmethod
    def _has_top_left_stack_badge(crop_bgr: np.ndarray) -> bool:
        """Detect bright yellow/orange stack-count pill in top-left corner (e.g. Remover x5/x7)."""
        r = cv2.resize(crop_bgr, (32, 32), interpolation=cv2.INTER_AREA)
        tl = r[2:12, 2:12]
        hsv = cv2.cvtColor(tl, cv2.COLOR_BGR2HSV)
        warm = (hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 140)
        return float(warm.mean()) > 0.14

    def _classify_template(self, crop_bgr: np.ndarray) -> tuple[Optional[str], float]:
        if self.feats_full is None or crop_bgr.size == 0:
            return None, 0.0
        has_badge = self._has_top_left_stack_badge(crop_bgr)
        if has_badge and self.feats_nobadge is not None:
            q = self._extract_lab(crop_bgr, mask_top_left=True)
            sims = self.feats_nobadge @ q
        else:
            q = self._extract_lab(crop_bgr, mask_top_left=False)
            sims = self.feats_full @ q
            if self.feats_nobadge is not None:
                q_nb = self._extract_lab(crop_bgr, mask_top_left=True)
                sims_nb = self.feats_nobadge @ q_nb
                sims = np.maximum(sims, 0.96 * sims_nb)
        idx = int(np.argmax(sims))
        raw_sim = float(sims[idx])
        conf = float(np.clip((raw_sim + 0.15) / 1.0, 0.0, 1.0))
        return self.item_ids[idx], round(conf, 4)

    def classify(self, crop_bgr: np.ndarray) -> tuple[Optional[str], float, Literal["onnx", "template", "none"]]:
        if self.onnx.available:
            pred, conf = self.onnx.predict(crop_bgr)
            if pred == "EMPTY" or conf >= 0.50:
                return pred, conf, "onnx"
            # Low-confidence ONNX: cross-check with <0.2ms Data Dragon LAB template
            t_id, t_conf = self._classify_template(crop_bgr)
            if t_id == pred and t_id is not None:
                return pred, round(min(1.0, max(conf, t_conf) + 0.08), 4), "onnx"
            if t_id is not None and t_conf >= 0.62 and conf < 0.42:
                return t_id, t_conf, "template"
            return pred, conf, "onnx"

        t_id, t_conf = self._classify_template(crop_bgr)
        if t_id is None:
            return None, 0.0, "none"
        return t_id, t_conf, "template"


class _AugmentIconClassifier:
    """Classifies Augment card icons via ONNX MobileNetV3 (with MD5 group resolution) or silhouette cosine."""

    def __init__(self, index: _P1CatalogIndex, models_dir: Path, threads: int = 2) -> None:
        self.index = index
        self.onnx = _ONNXIconModel(
            models_dir / "p1_augment_icon.onnx",
            models_dir / "p1_augment_labels.json",
            input_size=96,
            threads=threads,
        )
        self.aug_ids: list[str] = []
        self.feats: Optional[np.ndarray] = None
        self._build_template_index()

    @staticmethod
    def _extract_silhouette(img_bgr: np.ndarray, is_rgba: bool = False) -> np.ndarray:
        if is_rgba and img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
            # Composite official transparent PNG onto pitch-black background matching Set 19 card interior
            alpha = img_bgr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = img_bgr[:, :, :3].astype(np.float32) * alpha
            gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(img_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
        # Focus on central 76% where the augment glyph sits inside the circular/hex frame
        h, w = gray.shape[:2]
        inner = gray[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
        r = cv2.resize(inner, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        r = (r - r.mean()) / (r.std() + 1e-5)
        vec = r.reshape(-1)
        return vec / (np.linalg.norm(vec) + 1e-6)

    def _build_template_index(self) -> None:
        ids, vecs = [], []
        for aid, (_, ip) in self.index.augments.items():
            if ip is None or not ip.exists():
                continue
            im = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            ids.append(aid)
            vecs.append(self._extract_silhouette(im, is_rgba=(im.ndim == 3 and im.shape[2] == 4)))
        self.aug_ids = ids
        if vecs:
            self.feats = np.stack(vecs, axis=0)

    def resolve_group(self, rep_id: Optional[str], tier_hint: str = "unknown") -> tuple[Optional[str], list[str]]:
        if rep_id is None:
            return None, []
        members = self.onnx.group_to_ids.get(rep_id, [rep_id])
        if len(members) <= 1:
            return rep_id, members
        # Tier-aware disambiguation for pixel-identical icon pairs (e.g. Gold Circlet vs Prismatic Crown)
        if tier_hint == "prismatic":
            for m in members:
                if "Crown" in m or m.endswith("III") or "Prismatic" in m:
                    return m, members
        elif tier_hint == "gold":
            for m in members:
                if "Circlet" in m or "Crest" in m or m.endswith("II"):
                    return m, members
        elif tier_hint == "silver":
            for m in members:
                if m.endswith("I") and not m.endswith("II"):
                    return m, members
        return members[0], members

    def classify(
        self, crop_bgr: np.ndarray, tier_hint: str = "unknown"
    ) -> tuple[Optional[str], float, Literal["onnx", "template", "none"], list[str]]:
        if self.onnx.available:
            rep_id, conf, ratio = self.onnx.predict_with_margin(crop_bgr)
            resolved, members = self.resolve_group(rep_id, tier_hint=tier_hint)
            # With 295 classes + label smoothing, a clear top1/top2 ratio (>=3.0x) at p1>=0.25 is high certainty
            if conf >= 0.25 and ratio >= 3.0:
                conf = round(min(0.95, max(conf, 0.52 + 0.04 * min(ratio, 10.0))), 4)
            return resolved, conf, "onnx", members
        if self.feats is None or crop_bgr.size == 0:
            return None, 0.0, "none", []
        q = self._extract_silhouette(crop_bgr, is_rgba=False)
        sims = self.feats @ q
        idx = int(np.argmax(sims))
        conf = float(np.clip((float(sims[idx]) + 1.0) * 0.5, 0.0, 1.0))
        aid = self.aug_ids[idx]
        return aid, round(conf, 4), "template", [aid]


# ---------------------------------------------------------------------------
# Main P1 Recognizer
# ---------------------------------------------------------------------------


class P1Recognizer:
    """Pure-vision Phase 2 P1 Recognizer for CN PC TFT Set 19 16:9 frames."""

    # Calibrated 16:9 normalized geometry (invariant across standard & centered-shop HUD)
    ITEM_X1 = 0.0040
    ITEM_X2 = 0.0290
    ROW0_Y = 0.2420
    ROW_PITCH = 0.0496
    ITEM_H = 0.0445
    TRAIT_H = 0.0460

    AUG_CARD_CENTERS = (0.275, 0.500, 0.725)

    def __init__(
        self,
        roi_profile: ROIProfile,
        catalog: TFTCatalog,
        ocr: Optional[RapidOCR] = None,
        models_dir: str | Path = "models/p1",
        ocr_threads: int = 2,
        enable_dirty_roi_cache: bool = True,
        dirty_refresh_interval: int = 16,
    ) -> None:
        self.roi_profile = roi_profile
        self.catalog = catalog
        self.ocr = ocr or RapidOCR(intra_op_num_threads=ocr_threads, inter_op_num_threads=1)
        self.models_dir = Path(models_dir)
        self.enable_dirty_roi_cache = enable_dirty_roi_cache
        self.dirty_refresh_interval = max(1, dirty_refresh_interval)

        self.index = _P1CatalogIndex(catalog)
        self.item_clf = _ItemIconClassifier(self.index, self.models_dir, threads=ocr_threads)
        self.aug_clf = _AugmentIconClassifier(self.index, self.models_dir, threads=ocr_threads)

        # Per-slot/row dirty-ROI caches
        self._cache_source_id: str = ""
        self._cache_shape: tuple[int, int] = (0, 0)
        self._cache_last_fidx: int = -1
        self._cache_step: int = 0
        self._thumbs: dict[str, np.ndarray] = {}
        self._cached_obs: dict[str, object] = {}
        self._cached_step: dict[str, int] = {}

    def clear_cache(self) -> None:
        self._thumbs.clear()
        self._cached_obs.clear()
        self._cached_step.clear()
        self._cache_step = 0

    @staticmethod
    def _make_thumb(crop: np.ndarray, size: tuple[int, int] = (20, 14)) -> np.ndarray:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def _check_dirty_cache(self, key: str, crop: np.ndarray, thresh: float = 3.2):
        if not self.enable_dirty_roi_cache or crop.size == 0:
            return None, None
        thumb = self._make_thumb(crop)
        prev = self._thumbs.get(key)
        if prev is not None and key in self._cached_obs:
            mad = float(np.mean(np.abs(thumb - prev)))
            age = self._cache_step - self._cached_step.get(key, -999)
            if mad < thresh and age < self.dirty_refresh_interval:
                return self._cached_obs[key], thumb
        return None, thumb

    def _store_dirty_cache(self, key: str, obs: object, thumb: Optional[np.ndarray]) -> None:
        if not self.enable_dirty_roi_cache or thumb is None:
            return
        self._thumbs[key] = thumb
        self._cached_obs[key] = obs
        self._cached_step[key] = self._cache_step

    def recognize(
        self,
        frame_bgr: np.ndarray,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        source_id: str = "",
        run_items: bool = True,
        run_traits: bool = True,
        run_augments: bool = True,
    ) -> P1Observation:
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        vx, vy, vw, vh = self.roi_profile.compute_virtual_16x9_viewport(w, h)
        sub_ms: dict[str, float] = {}

        if self.enable_dirty_roi_cache:
            if (
                source_id != self._cache_source_id
                or (h, w) != self._cache_shape
                or frame_index < self._cache_last_fidx
                or (source_id == "" and frame_index == self._cache_last_fidx)
            ):
                self.clear_cache()
            self._cache_source_id = source_id
            self._cache_shape = (h, w)
            self._cache_last_fidx = frame_index
            self._cache_step += 1

        # 1. Augment 3-choice modal (check first; when open it dims the left panel)
        aug_open = False
        aug_reason = "not_checked"
        augments: list[AugmentChoiceObservation] = []
        if run_augments:
            t0 = time.perf_counter()
            aug_open, aug_reason, augments = self._recognize_augments(frame_bgr, vx, vy, vw, vh)
            sub_ms["augments"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Item Bench (10 fixed left-edge slots)
        items: list[ItemSlotObservation] = []
        if run_items:
            t0 = time.perf_counter()
            items = self._recognize_items(frame_bgr, vx, vy, vw, vh, dimmed_overlay=aug_open)
            sub_ms["items"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # 3. Traits Panel (9 vertical rows beside Item Bench)
        traits: list[TraitObservation] = []
        if run_traits:
            t0 = time.perf_counter()
            traits = self._recognize_traits(frame_bgr, vx, vy, vw, vh, dimmed_overlay=aug_open)
            sub_ms["traits"] = round((time.perf_counter() - t0) * 1000.0, 2)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return P1Observation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            source_id=source_id,
            frame_width=w,
            frame_height=h,
            items=items,
            traits=traits,
            augment_modal_open=aug_open,
            augment_modal_reason=aug_reason,
            augments=augments,
            latency_ms=total_ms,
            sub_latencies_ms=sub_ms,
        )

    # ------------------------------------------------------------------
    # 1. Item Bench Recognition (10 slots)
    # ------------------------------------------------------------------

    def _recognize_items(
        self,
        frame_bgr: np.ndarray,
        vx: int,
        vy: int,
        vw: int,
        vh: int,
        dimmed_overlay: bool = False,
    ) -> list[ItemSlotObservation]:
        x1 = vx + int(round(self.ITEM_X1 * vw))
        x2 = vx + int(round(self.ITEM_X2 * vw))
        results: list[ItemSlotObservation] = []

        for k in range(10):
            y1 = vy + int(round((self.ROW0_Y + k * self.ROW_PITCH) * vh))
            y2 = vy + int(round((self.ROW0_Y + k * self.ROW_PITCH + self.ITEM_H) * vh))
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                results.append(ItemSlotObservation(slot_index=k, state="unknown", reason="empty_crop"))
                continue

            ckey = f"p1_item_{k}"
            cached, thumb = self._check_dirty_cache(ckey, crop, thresh=3.0)
            if cached is not None:
                results.append(cached.model_copy(update={"from_cache": True}))
                continue

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            inner = gray[4:-4, 4:-4] if gray.shape[0] > 10 and gray.shape[1] > 10 else gray
            mean_val = float(inner.mean())
            std_val = float(inner.std())

            if std_val < 10.0 and mean_val < 25.0:
                obs = ItemSlotObservation(
                    slot_index=k,
                    state="empty",
                    status=ObservationStatus.OBSERVED,
                    confidence=0.98,
                    backend="none",
                    reason=f"empty_slot(m={mean_val:.1f},s={std_val:.1f})",
                )
            elif dimmed_overlay and std_val < 18.0:
                obs = ItemSlotObservation(
                    slot_index=k,
                    state="unknown",
                    status=ObservationStatus.UNKNOWN,
                    confidence=0.0,
                    backend="none",
                    reason="dimmed_under_modal",
                )
            else:
                item_id, conf, backend = self.item_clf.classify(crop)
                if item_id == "EMPTY":
                    obs = ItemSlotObservation(
                        slot_index=k,
                        state="empty",
                        status=ObservationStatus.OBSERVED,
                        confidence=conf,
                        backend=backend,
                        reason="onnx_empty",
                    )
                else:
                    min_conf = 0.50 if backend == "onnx" else 0.56
                    if item_id and item_id in self.index.items and conf >= min_conf:
                        obs = ItemSlotObservation(
                            slot_index=k,
                            state="item",
                            status=ObservationStatus.OBSERVED,
                            item_id=item_id,
                            item_name=self.index.items[item_id][0],
                            confidence=conf,
                            backend=backend,
                            reason=f"{backend}_match",
                        )
                    else:
                        obs = ItemSlotObservation(
                            slot_index=k,
                            state="unknown",
                            status=ObservationStatus.UNKNOWN,
                            item_id=item_id,
                            item_name=self.index.items[item_id][0] if item_id in self.index.items else None,
                            confidence=conf,
                            backend=backend,
                            reason=f"low_conf({conf:.2f})",
                        )
            self._store_dirty_cache(ckey, obs, thumb)
            results.append(obs)
        return results

    # ------------------------------------------------------------------
    # 2. Traits Panel Recognition (9 rows)
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_trait_badge(badge_bgr: np.ndarray) -> tuple[bool, Literal["inactive", "bronze", "silver", "gold", "prismatic", "unique", "unknown"]]:
        hsv = cv2.cvtColor(badge_bgr, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        sat_hi = float((s_ch > 65).mean())
        v_hi = float((v_ch > 140).mean())
        is_active = (sat_hi > 0.55) or (v_hi > 0.35)
        if not is_active:
            return False, "inactive"

        # Determine active tier from dominant high-value/high-saturation hue
        bright_mask = (v_ch > 80) & (s_ch > 50)
        if float(bright_mask.mean()) < 0.12:
            # High brightness, low saturation -> silver/platinum or prismatic
            return True, "silver"

        hues_rad = h_ch[bright_mask].astype(np.float32) * (2.0 * np.pi / 180.0)
        mean_r = float(np.hypot(np.mean(np.cos(hues_rad)), np.mean(np.sin(hues_rad))))
        h_circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(max(mean_r, 1e-5)))))
        h_med = float(np.median(h_ch[bright_mask]))
        v_med = float(np.median(v_ch[bright_mask]))

        if h_circ_std > 1.15:
            return True, "prismatic"
        if 18 <= h_med <= 34 and v_med > 145:
            return True, "gold"
        if 6 <= h_med <= 22 and v_med > 165:
            return True, "unique"
        if h_med <= 25 or h_med >= 165:
            return True, "bronze"
        return True, "gold"

    def _recognize_traits(
        self,
        frame_bgr: np.ndarray,
        vx: int,
        vy: int,
        vw: int,
        vh: int,
        dimmed_overlay: bool = False,
    ) -> list[TraitObservation]:
        traits: list[TraitObservation] = []
        consecutive_empty = 0

        for r in range(9):
            y1 = vy + int(round((self.ROW0_Y + r * self.ROW_PITCH) * vh))
            y2 = vy + int(round((self.ROW0_Y + r * self.ROW_PITCH + self.TRAIT_H) * vh))
            row_crop = frame_bgr[y1:y2, vx + int(0.031 * vw) : vx + int(0.135 * vw)]
            if row_crop.size == 0:
                continue

            badge = frame_bgr[y1 + 2 : y2 - 2, vx + int(0.0315 * vw) : vx + int(0.0535 * vw)]
            if badge.size == 0:
                continue
            bgray = cv2.cvtColor(badge, cv2.COLOR_BGR2GRAY)
            edges = float(np.abs(cv2.Sobel(bgray, cv2.CV_32F, 1, 1, ksize=3)).mean())

            # Under Augment modal the left traits panel is heavily dimmed
            edge_thresh = 8.0 if dimmed_overlay else 14.0
            if edges < edge_thresh:
                consecutive_empty += 1
                if consecutive_empty >= 2:
                    break
                continue
            consecutive_empty = 0

            ckey = f"p1_trait_{r}"
            cached, thumb = self._check_dirty_cache(ckey, row_crop, thresh=3.5)
            if cached is not None:
                traits.append(cached.model_copy(update={"from_cache": True}))
                continue

            is_active, tier = self._classify_trait_badge(badge)
            if dimmed_overlay:
                is_active = False
                tier = "unknown"

            # Single-crop [count + trait name] on top 58% of row (2x faster + avoids single-digit errors)
            top_h = max(8, int((y2 - y1) * 0.58))
            top_crop = frame_bgr[y1 : y1 + top_h, vx + int(0.054 * vw) : vx + int(0.135 * vw)]
            top_up = cv2.resize(top_crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
            res_t, _ = self.ocr(top_up, use_det=False, use_cls=False, use_rec=True)
            raw_txt = res_t[0][0].strip() if res_t else ""
            ocr_conf = float(res_t[0][1]) if res_t else 0.0

            count: Optional[int] = None
            name_part = raw_txt
            m_lead = re.match(r"^(\d{1,2})\s*(.+)$", raw_txt)
            if m_lead:
                val = int(m_lead.group(1))
                if 1 <= val <= 12:
                    count = val
                    name_part = m_lead.group(2).strip()
                    is_active = True

            tid, tname, match_score = self.index.match_trait(name_part, min_score=0.55)

            # For inactive or count-missing rows, read bottom-half "N/M" or "N>M" ratio when trait matched
            if tid is not None and count is None:
                bot_crop = frame_bgr[y1 + int((y2 - y1) * 0.48) : y2, vx + int(0.055 * vw) : vx + int(0.105 * vw)]
                if bot_crop.size > 0:
                    bot_up = cv2.resize(bot_crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
                    res_b, _ = self.ocr(bot_up, use_det=False, use_cls=False, use_rec=True)
                    btxt = res_b[0][0].strip() if res_b else ""
                    m_bp = re.match(r"^(\d{1,2})\s*[/\\>]", btxt)
                    if m_bp:
                        v = int(m_bp.group(1))
                        if 1 <= v <= 12:
                            count = v

            if tid is not None:
                obs = TraitObservation(
                    row_index=r,
                    status=ObservationStatus.OBSERVED,
                    trait_id=tid,
                    trait_name=tname,
                    count=count,
                    active=is_active,
                    tier=tier,
                    confidence=round(min(1.0, 0.55 * match_score + 0.45 * ocr_conf), 4),
                    raw_text=raw_txt,
                    reason="matched",
                )
            else:
                obs = TraitObservation(
                    row_index=r,
                    status=ObservationStatus.UNKNOWN,
                    active=is_active,
                    tier=tier,
                    confidence=round(match_score, 4),
                    raw_text=raw_txt,
                    reason="no_trait_match",
                )
            self._store_dirty_cache(ckey, obs, thumb)
            if obs.status == ObservationStatus.OBSERVED:
                traits.append(obs)
        return traits

    # ------------------------------------------------------------------
    # 3. Augment 3-Choice Modal Detection & Dual-Modal Recognition
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_augment_tier(icon_bgr: np.ndarray) -> Literal["silver", "gold", "prismatic", "unknown"]:
        hsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        fg = v_ch > 90
        if float(fg.mean()) < 0.04:
            return "unknown"
        purple_magenta = ((h_ch >= 115) & (h_ch <= 165) & (s_ch > 75) & (v_ch > 95)).mean()
        gold_frac = ((h_ch >= 15) & (h_ch <= 36) & (s_ch > 90) & (v_ch > 95)).mean()
        white_bright = ((s_ch < 45) & (v_ch > 180)).mean()

        if purple_magenta > 0.045 and white_bright > 0.05:
            return "prismatic"
        if gold_frac > 0.06:
            return "gold"
        return "silver"

    def _fast_augment_modal_precheck(
        self, frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int
    ) -> tuple[bool, str]:
        """<0.5ms geometric + brightness precheck to gate Augment OCR."""
        # 1. All 3 symmetric card dark lower interiors (y=0.54..0.68) must be pitch-dark
        for cx in self.AUG_CARD_CENTERS:
            c = frame_bgr[
                vy + int(0.54 * vh) : vy + int(0.68 * vh),
                vx + int((cx - 0.055) * vw) : vx + int((cx + 0.055) * vw),
            ]
            if c.size == 0:
                return False, "empty_card_crop"
            gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            if float(gray.mean()) > 62.0 or float((gray < 55).mean()) < 0.65:
                return False, "cards_not_dark"

        # 2. Centered header "选择一个" white strokes (y=0.160..0.212, x=0.440..0.560)
        hdr = frame_bgr[
            vy + int(0.160 * vh) : vy + int(0.212 * vh),
            vx + int(0.440 * vw) : vx + int(0.560 * vw),
        ]
        if hdr.size == 0:
            return False, "empty_hdr"
        hgray = cv2.cvtColor(hdr, cv2.COLOR_BGR2GRAY)
        white_frac = float((hgray > 205).mean())
        if not (0.025 <= white_frac <= 0.35):
            return False, f"hdr_white_out_of_range({white_frac:.3f})"
        return True, "precheck_pass"

    def _recognize_augments(
        self, frame_bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int
    ) -> tuple[bool, str, list[AugmentChoiceObservation]]:
        pre_ok, pre_reason = self._fast_augment_modal_precheck(frame_bgr, vx, vy, vw, vh)
        if not pre_ok:
            return False, pre_reason, []

        # Confirm header says "选择一个" via single zero-DBNet rec call (~15ms)
        hdr = frame_bgr[
            vy + int(0.160 * vh) : vy + int(0.212 * vh),
            vx + int(0.440 * vw) : vx + int(0.560 * vw),
        ]
        res_h, _ = self.ocr(hdr, use_det=False, use_cls=False, use_rec=True)
        htxt = res_h[0][0].strip() if res_h else ""
        if "选择" not in htxt and "强化" not in htxt:
            return False, f"hdr_ocr_mismatch({htxt!r})", []

        cards: list[AugmentChoiceObservation] = []
        for idx, cx in enumerate(self.AUG_CARD_CENTERS):
            title_crop = frame_bgr[
                vy + int(0.484 * vh) : vy + int(0.526 * vh),
                vx + int((cx - 0.078) * vw) : vx + int((cx + 0.078) * vw),
            ]
            icon_crop = frame_bgr[
                vy + int(0.305 * vh) : vy + int(0.460 * vh),
                vx + int((cx - 0.052) * vw) : vx + int((cx + 0.052) * vw),
            ]
            if title_crop.size == 0 or icon_crop.size == 0:
                cards.append(AugmentChoiceObservation(card_index=idx, reason="empty_crop"))
                continue

            # Fade-in guard: skip mid-fade dark cards (like aug_liuxu_t0611) cleanly
            tgray = cv2.cvtColor(title_crop, cv2.COLOR_BGR2GRAY)
            if float(np.percentile(tgray, 98)) < 145.0:
                cards.append(
                    AugmentChoiceObservation(
                        card_index=idx,
                        status=ObservationStatus.UNKNOWN,
                        reason="card_fading_in",
                    )
                )
                continue

            tier = self._classify_augment_tier(icon_crop)

            # 1. Title OCR (1.8x upscale + contrast fallback for thin-stroke titles like '一二二三')
            t_up = cv2.resize(title_crop, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
            rt, _ = self.ocr(t_up, use_det=False, use_cls=False, use_rec=True)
            ocr_txt = rt[0][0].strip() if rt else ""
            ocr_raw_conf = float(rt[0][1]) if rt else 0.0
            if not ocr_txt:
                # Binary white-stroke extraction on black card interior (recovers thin strokes like 一二二三)
                bin_img = np.where(cv2.cvtColor(t_up, cv2.COLOR_BGR2GRAY) > 135, 255, 0).astype(np.uint8)
                bin_bgr = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)
                rt2, _ = self.ocr(bin_bgr, use_det=False, use_cls=False, use_rec=True)
                if rt2:
                    ocr_txt = rt2[0][0].strip()
                    ocr_raw_conf = float(rt2[0][1])

            ocr_id, ocr_name, ocr_score = self.index.match_augment(ocr_txt, tier_hint=tier, min_score=0.56)

            # 2. Visual Icon Classifier (ONNX MobileNetV3 when trained, else silhouette cosine)
            vis_id, vis_score, vis_backend, vis_members = self.aug_clf.classify(icon_crop, tier_hint=tier)

            # 3. Dual-Modal Fusion
            chosen_id: Optional[str] = None
            chosen_conf = 0.0
            reason = ""
            if ocr_id is not None and (vis_id == ocr_id or ocr_id in vis_members):
                chosen_id = ocr_id
                chosen_conf = round(min(1.0, max(ocr_score, vis_score) + 0.05), 4)
                reason = f"ocr+{vis_backend}_agree"
            elif ocr_id is not None and ocr_score >= 0.72:
                chosen_id = ocr_id
                chosen_conf = round(min(1.0, 0.7 * ocr_score + 0.3 * ocr_raw_conf), 4)
                reason = "ocr_primary"
            elif vis_backend == "onnx" and vis_id is not None and vis_score >= 0.65:
                chosen_id = vis_id
                chosen_conf = vis_score
                reason = "onnx_visual_primary"
            elif ocr_id is not None:
                chosen_id = ocr_id
                chosen_conf = round(ocr_score * 0.9, 4)
                reason = "ocr_fallback"
            elif vis_backend == "onnx" and vis_id is not None and vis_score >= 0.45:
                chosen_id = vis_id
                chosen_conf = vis_score
                reason = "onnx_fallback"
            elif vis_id is not None and vis_score >= 0.88:
                chosen_id = vis_id
                chosen_conf = round(vis_score * 0.85, 4)
                reason = f"{vis_backend}_fallback"

            # Handle Set 19 dynamic gold-payout augments (e.g. "获得21金币") not listed verbatim in Data Dragon
            if chosen_id is None and re.fullmatch(r"获得\d+金币", ocr_txt):
                cards.append(
                    AugmentChoiceObservation(
                        card_index=idx,
                        status=ObservationStatus.OBSERVED,
                        augment_id="DYNAMIC_GAIN_GOLD",
                        augment_name=ocr_txt,
                        tier=tier,
                        confidence=round(max(0.85, ocr_raw_conf), 4),
                        ocr_text=ocr_txt,
                        ocr_score=1.0,
                        visual_match_id=vis_id,
                        visual_score=vis_score,
                        visual_backend=vis_backend,
                        reason="dynamic_gold_augment",
                    )
                )
                continue

            if chosen_id is not None and chosen_id in self.index.augments:
                cards.append(
                    AugmentChoiceObservation(
                        card_index=idx,
                        status=ObservationStatus.OBSERVED,
                        augment_id=chosen_id,
                        augment_name=self.index.augments[chosen_id][0],
                        tier=tier,
                        confidence=chosen_conf,
                        ocr_text=ocr_txt,
                        ocr_score=ocr_score,
                        visual_match_id=vis_id,
                        visual_score=vis_score,
                        visual_backend=vis_backend,
                        reason=reason,
                    )
                )
            else:
                cards.append(
                    AugmentChoiceObservation(
                        card_index=idx,
                        status=ObservationStatus.UNKNOWN,
                        tier=tier,
                        confidence=round(max(ocr_score, vis_score), 4),
                        ocr_text=ocr_txt,
                        ocr_score=ocr_score,
                        visual_match_id=vis_id,
                        visual_score=vis_score,
                        visual_backend=vis_backend,
                        reason="unresolved",
                    )
                )

        return True, f"modal_open({htxt})", cards
