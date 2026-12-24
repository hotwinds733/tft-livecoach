"""Independent test set evaluation & hardware benchmark harness (Phase 1 / 1.1).

Enforces strict author/match-level dev/test isolation (zero same-match frame leakage).
Computes legacy metrics (for v2.3 comparability) AND strict disaggregated shop metrics:
- shop_visible_champ: accuracy on visible champion slots only (visible-but-rejected = incorrect)
- shop_empty: accuracy and false-alarm / rejection rate on EMPTY slots only
- shop_occluded: false-positive rate on occluded/hidden UNKNOWN slots only
- shop_all5_strict_visible: whole-shop 5/5 exact match ONLY on frames with 5 determinable visible slots
  (zero null slots, zero UNKNOWN slots), with explicit numerator, denominator, and excluded counts.
Also supports optional causal tracker parallel evaluation and per-author raw count breakdowns.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import psutil

from tft_livecoach.core.schemas import (
    ObservationStatus,
    P0Observation,
    ShopSlotState,
)


@dataclass
class FieldMetrics:
    name: str
    total: int = 0
    correct: int = 0
    rejected: int = 0
    wrong: int = 0
    excluded: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return round(self.correct / self.total, 4) if self.total else 0.0

    @property
    def rejection_rate(self) -> float:
        return round(self.rejected / self.total, 4) if self.total else 0.0

    @property
    def error_rate(self) -> float:
        return round(self.wrong / self.total, 4) if self.total else 0.0

    @property
    def precision_on_predicted(self) -> float:
        predicted = self.total - self.rejected
        return round(self.correct / predicted, 4) if predicted else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total": self.total,
            "correct": self.correct,
            "rejected": self.rejected,
            "wrong": self.wrong,
            "excluded": self.excluded,
            "accuracy": self.accuracy,
            "rejection_rate": self.rejection_rate,
            "error_rate": self.error_rate,
            "precision_on_predicted": self.precision_on_predicted,
            "sample_failures": self.failures[:20],
        }


def _new_metric_bundle() -> dict[str, FieldMetrics]:
    return {
        "stage": FieldMetrics("stage"),
        "gold": FieldMetrics("gold"),
        "level": FieldMetrics("level"),
        "hp": FieldMetrics("hp"),
        # Legacy combined shop metrics (preserved for v2.3 comparability)
        "shop_slot": FieldMetrics("shop_slot"),
        "shop_all5": FieldMetrics("shop_all5"),
        # Strict disaggregated shop metrics (Codex Phase 1.1 audit requirements)
        "shop_visible_champ": FieldMetrics("shop_visible_champ"),
        "shop_empty": FieldMetrics("shop_empty"),
        "shop_occluded": FieldMetrics("shop_occluded"),
        "shop_all5_strict_visible": FieldMetrics("shop_all5_strict_visible"),
        "shop_all5_all_nonnull": FieldMetrics("shop_all5_all_nonnull"),
    }


def validate_no_split_leakage(annotations: list[dict[str, Any]]) -> None:
    """Strictly verify zero match/author overlap between dev and test splits."""
    dev_videos: set[str] = set()
    test_videos: set[str] = set()
    dev_authors: set[str] = set()
    test_authors: set[str] = set()

    for row in annotations:
        split = row.get("split", "test")
        vid = str(row.get("video_id", ""))
        author = str(row.get("author", ""))
        if split == "dev":
            if vid:
                dev_videos.add(vid)
            if author:
                dev_authors.add(author)
        elif split == "test":
            if vid:
                test_videos.add(vid)
            if author:
                test_authors.add(author)

    vid_overlap = dev_videos & test_videos
    author_overlap = dev_authors & test_authors
    if vid_overlap:
        raise ValueError(f"DATA LEAKAGE: videos appear in both dev and test splits: {vid_overlap}")
    if author_overlap:
        raise ValueError(f"DATA LEAKAGE: authors appear in both dev and test splits: {author_overlap}")


def collect_hardware_info() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "logical_cores": os.cpu_count(),
        "ram_total_gb": round(mem.total / (1024**3), 2),
    }


def _score_one_frame(
    metrics: dict[str, FieldMetrics],
    obs: P0Observation,
    gt: dict[str, Any],
    meta_ref: dict[str, Any],
) -> None:
    # 1. Scalar P0 fields
    for field_name in ("stage", "gold", "level", "hp"):
        if field_name not in gt or gt[field_name] is None:
            metrics[field_name].excluded += 1
            continue
        gt_val = gt[field_name]
        pred_obj = getattr(obs, field_name)
        m = metrics[field_name]
        m.total += 1
        if gt_val == "UNKNOWN":
            if pred_obj.status == ObservationStatus.UNKNOWN:
                m.correct += 1
            else:
                m.wrong += 1
                m.failures.append(
                    {**meta_ref, "gt": gt_val, "pred": pred_obj.value, "raw": pred_obj.raw_text, "reason": "false_positive_on_unknown"}
                )
            continue

        if pred_obj.status == ObservationStatus.UNKNOWN or pred_obj.value is None:
            m.rejected += 1
            m.failures.append(
                {**meta_ref, "gt": gt_val, "pred": None, "raw": pred_obj.raw_text, "reason": f"rejected:{pred_obj.reason}"}
            )
        elif str(pred_obj.value) == str(gt_val):
            m.correct += 1
        else:
            m.wrong += 1
            m.failures.append(
                {**meta_ref, "gt": gt_val, "pred": pred_obj.value, "raw": pred_obj.raw_text, "reason": "misrecognized"}
            )

    # 2. Shop 5 slots (legacy + strict disaggregated)
    gt_shop = gt.get("shop")
    if not isinstance(gt_shop, list) or len(gt_shop) != 5:
        metrics["shop_all5"].excluded += 1
        metrics["shop_all5_strict_visible"].excluded += 1
        metrics["shop_all5_all_nonnull"].excluded += 1
        return

    has_null_slot = any(x is None for x in gt_shop)
    has_unknown_slot = any(x == "UNKNOWN" for x in gt_shop)

    all5_ok = True
    all5_any_rejected = False
    slot_diffs: list[dict[str, Any]] = []

    for idx in range(5):
        gt_slot = gt_shop[idx]
        if gt_slot is None:
            metrics["shop_slot"].excluded += 1
            metrics["shop_visible_champ"].excluded += 1
            metrics["shop_empty"].excluded += 1
            metrics["shop_occluded"].excluded += 1
            continue

        pred_slot = obs.shop[idx] if idx < len(obs.shop) else None
        if pred_slot is None or pred_slot.state == ShopSlotState.UNKNOWN:
            pred_label = "UNKNOWN"
            pred_ocr = pred_slot.ocr_text if pred_slot else ""
            pred_reason = pred_slot.reason if pred_slot else "missing"
        elif pred_slot.state == ShopSlotState.EMPTY_OR_BOUGHT:
            pred_label = "EMPTY"
            pred_ocr = pred_slot.ocr_text
            pred_reason = pred_slot.reason
        else:
            pred_label = pred_slot.champion_name or "UNKNOWN"
            pred_ocr = pred_slot.ocr_text
            pred_reason = pred_slot.reason

        # Legacy combined shop_slot
        ms = metrics["shop_slot"]
        ms.total += 1
        if pred_label == gt_slot:
            ms.correct += 1
        elif pred_label == "UNKNOWN" and gt_slot != "UNKNOWN":
            ms.rejected += 1
            all5_ok = False
            all5_any_rejected = True
            slot_diffs.append({"slot": idx, "gt": gt_slot, "pred": pred_label, "ocr": pred_ocr})
            ms.failures.append({**meta_ref, "slot": idx, "gt": gt_slot, "pred": pred_label, "ocr": pred_ocr, "reason": pred_reason})
        else:
            ms.wrong += 1
            all5_ok = False
            slot_diffs.append({"slot": idx, "gt": gt_slot, "pred": pred_label, "ocr": pred_ocr})
            ms.failures.append({**meta_ref, "slot": idx, "gt": gt_slot, "pred": pred_label, "ocr": pred_ocr, "reason": "misrecognized"})

        # Strict disaggregated per-category shop metrics
        if gt_slot == "UNKNOWN":
            metrics["shop_visible_champ"].excluded += 1
            metrics["shop_empty"].excluded += 1
            mo = metrics["shop_occluded"]
            mo.total += 1
            if pred_label == "UNKNOWN":
                mo.correct += 1
            else:
                mo.wrong += 1  # False positive on occluded/hidden slot
                mo.failures.append({**meta_ref, "slot": idx, "gt": "UNKNOWN", "pred": pred_label, "ocr": pred_ocr, "reason": "occluded_false_positive"})
        elif gt_slot == "EMPTY":
            metrics["shop_visible_champ"].excluded += 1
            metrics["shop_occluded"].excluded += 1
            me = metrics["shop_empty"]
            me.total += 1
            if pred_label == "EMPTY":
                me.correct += 1
            elif pred_label == "UNKNOWN":
                me.rejected += 1
                me.failures.append({**meta_ref, "slot": idx, "gt": "EMPTY", "pred": "UNKNOWN", "ocr": pred_ocr, "reason": pred_reason})
            else:
                me.wrong += 1
                me.failures.append({**meta_ref, "slot": idx, "gt": "EMPTY", "pred": pred_label, "ocr": pred_ocr, "reason": "empty_misread_as_champ"})
        else:
            # Real visible champion card slot
            metrics["shop_empty"].excluded += 1
            metrics["shop_occluded"].excluded += 1
            mc = metrics["shop_visible_champ"]
            mc.total += 1
            if pred_label == gt_slot:
                mc.correct += 1
            elif pred_label == "UNKNOWN":
                # Visible-but-rejected MUST count as not correct (recorded in rejected; accuracy = correct/total)
                mc.rejected += 1
                mc.failures.append({**meta_ref, "slot": idx, "gt": gt_slot, "pred": "UNKNOWN", "ocr": pred_ocr, "reason": pred_reason})
            else:
                mc.wrong += 1
                mc.failures.append({**meta_ref, "slot": idx, "gt": gt_slot, "pred": pred_label, "ocr": pred_ocr, "reason": "champ_misrecognized"})

    # Legacy shop_all5 (kept for comparability with v2.3)
    m5 = metrics["shop_all5"]
    m5.total += 1
    if all5_ok:
        m5.correct += 1
    elif all5_any_rejected and all(d["pred"] == "UNKNOWN" for d in slot_diffs):
        m5.rejected += 1
        m5.failures.append({**meta_ref, "diffs": slot_diffs})
    else:
        m5.wrong += 1
        m5.failures.append({**meta_ref, "diffs": slot_diffs})

    # Strict all-5 non-null (blocks frames with any null slot)
    m5_nn = metrics["shop_all5_all_nonnull"]
    if has_null_slot:
        m5_nn.excluded += 1
    else:
        m5_nn.total += 1
        if all5_ok:
            m5_nn.correct += 1
        elif all5_any_rejected and all(d["pred"] == "UNKNOWN" for d in slot_diffs):
            m5_nn.rejected += 1
            m5_nn.failures.append({**meta_ref, "diffs": slot_diffs})
        else:
            m5_nn.wrong += 1
            m5_nn.failures.append({**meta_ref, "diffs": slot_diffs})

    # Strict all-5 visible determinable (blocks any null slot OR any UNKNOWN slot)
    m5_vis = metrics["shop_all5_strict_visible"]
    if has_null_slot or has_unknown_slot:
        m5_vis.excluded += 1
    else:
        m5_vis.total += 1
        if all5_ok:
            m5_vis.correct += 1
        elif all5_any_rejected and all(d["pred"] == "UNKNOWN" for d in slot_diffs):
            m5_vis.rejected += 1
            m5_vis.failures.append({**meta_ref, "diffs": slot_diffs})
        else:
            m5_vis.wrong += 1
            m5_vis.failures.append({**meta_ref, "diffs": slot_diffs})


def evaluate_dataset(
    annotations_path: str | Path,
    predict_fn: Callable[[np.ndarray, int, float, str], P0Observation],
    split: str = "test",
    base_dir: Optional[Path] = None,
    include_frame_predictions: bool = True,
) -> dict[str, Any]:
    """Run evaluation on labeled frames strictly matching `split`, measuring accuracy & runtime."""
    ann_path = Path(annotations_path)
    with ann_path.open("r", encoding="utf-8") as f:
        all_rows = json.load(f)

    validate_no_split_leakage(all_rows)
    rows = [r for r in all_rows if r.get("split") == split]
    if not rows:
        raise ValueError(f"No rows found for split='{split}' in {ann_path}")

    metrics = _new_metric_bundle()
    per_author_metrics: dict[str, dict[str, FieldMetrics]] = {}

    latencies_ms: list[float] = []
    read_latencies_ms: list[float] = []
    sub_latencies: dict[str, list[float]] = {}
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    rss_samples_mb: list[float] = []
    per_video_counts: dict[str, int] = {}
    per_author_counts: dict[str, int] = {}
    frame_predictions: list[dict[str, Any]] = []
    wall_start = time.perf_counter()

    root = base_dir or ann_path.parent
    for row in rows:
        img_rel = row["image_path"]
        img_path = Path(img_rel) if Path(img_rel).is_absolute() else (root / img_rel)
        t_read0 = time.perf_counter()
        frame = cv2.imread(str(img_path))
        read_ms = (time.perf_counter() - t_read0) * 1000.0
        if frame is None:
            raise FileNotFoundError(f"Could not read annotated image: {img_path}")
        read_latencies_ms.append(read_ms)

        vid = row.get("video_id", "unknown")
        author = row.get("author", "unknown")
        per_video_counts[vid] = per_video_counts.get(vid, 0) + 1
        per_author_counts[author] = per_author_counts.get(author, 0) + 1
        if author not in per_author_metrics:
            per_author_metrics[author] = _new_metric_bundle()

        t0 = time.perf_counter()
        obs = predict_fn(frame, int(row.get("frame_index", 0)), float(row.get("timestamp_sec", 0.0)), vid)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        for k, v in obs.sub_latencies_ms.items():
            sub_latencies.setdefault(k, []).append(v)
        rss_samples_mb.append(proc.memory_info().rss / (1024**2))

        gt = row["ground_truth"]
        meta_ref = {
            "video_id": vid,
            "author": author,
            "timestamp_sec": row.get("timestamp_sec"),
            "image_path": str(img_rel),
        }

        _score_one_frame(metrics, obs, gt, meta_ref)
        _score_one_frame(per_author_metrics[author], obs, gt, meta_ref)

        if include_frame_predictions:
            pred_shop = [
                ("EMPTY" if s.state == ShopSlotState.EMPTY_OR_BOUGHT else (s.champion_name or "UNKNOWN"))
                if s.state != ShopSlotState.UNKNOWN
                else "UNKNOWN"
                for s in obs.shop
            ]
            frame_predictions.append(
                {
                    **meta_ref,
                    "read_ms": round(read_ms, 2),
                    "infer_ms": round(dt_ms, 2),
                    "gt": gt,
                    "pred": {
                        "stage": obs.stage.value if obs.stage.status != ObservationStatus.UNKNOWN else "UNKNOWN",
                        "gold": obs.gold.value if obs.gold.status != ObservationStatus.UNKNOWN else "UNKNOWN",
                        "level": obs.level.value if obs.level.status != ObservationStatus.UNKNOWN else "UNKNOWN",
                        "hp": obs.hp.value if obs.hp.status != ObservationStatus.UNKNOWN else "UNKNOWN",
                        "shop": pred_shop,
                    },
                    "raw": {
                        "stage": obs.stage.raw_text,
                        "gold": obs.gold.raw_text,
                        "level": obs.level.raw_text,
                        "hp": obs.hp.raw_text,
                    },
                }
            )

    wall_elapsed = max(time.perf_counter() - wall_start, 1e-6)
    cpu_pct = proc.cpu_percent(interval=None)
    lat_arr = np.array(latencies_ms, dtype=np.float64)
    read_arr = np.array(read_latencies_ms, dtype=np.float64)
    total_arr = lat_arr + read_arr

    return {
        "split": split,
        "num_frames": len(rows),
        "per_video_counts": per_video_counts,
        "per_author_counts": per_author_counts,
        "hardware": collect_hardware_info(),
        "performance": {
            "timing_stop_point": "single_frame_state_ready (excludes UI render; read_ms reported separately)",
            "wall_elapsed_sec": round(wall_elapsed, 2),
            "throughput_fps": round(len(rows) / wall_elapsed, 2),
            "read_mean_ms": round(float(np.mean(read_arr)), 2),
            "latency_mean_ms": round(float(np.mean(lat_arr)), 2),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "read_plus_infer_p95_ms": round(float(np.percentile(total_arr, 95)), 2),
            "sub_latencies_mean_ms": {k: round(float(np.mean(v)), 2) for k, v in sub_latencies.items()},
            "rss_memory_mean_mb": round(float(np.mean(rss_samples_mb)), 1),
            "rss_memory_peak_mb": round(float(np.max(rss_samples_mb)), 1),
            "process_cpu_percent": round(cpu_pct, 1),
        },
        "metrics": {k: v.to_dict() for k, v in metrics.items()},
        "per_author_metrics": {
            author: {k: v.to_dict() for k, v in bundle.items()}
            for author, bundle in per_author_metrics.items()
        },
        "frame_predictions": frame_predictions,
    }
