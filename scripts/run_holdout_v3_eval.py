"""Reproducible Phase 1.1 holdout evaluation script: v2.3 vs frozen v3 (stateless, avatar-lock, causal)."""
from __future__ import annotations

import json
from pathlib import Path

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import P0Observation
from tft_livecoach.eval.evaluator import evaluate_dataset
from tft_livecoach.state.causal_tracker import CausalGameStateTracker
from tft_livecoach.vision.p0_recognizer import P0Recognizer
from tft_livecoach.vision.p0_recognizer_v23 import P0Recognizer as P0RecognizerV23


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ann_path = root / "data/annotations/test_holdout_v3_new2.json"
    out_dir = root / "data/exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    catalog = TFTCatalog(root / "data/static/ddragon")

    # 1. Preserved v2.3 baseline
    rec_v23 = P0RecognizerV23(roi_profile=roi, catalog=catalog)
    res_v23 = evaluate_dataset(
        ann_path,
        lambda f, idx, ts, vid: rec_v23.recognize(f, frame_index=idx, timestamp_sec=ts, source_id=vid),
        split="test",
    )
    (out_dir / "eval_holdout_new2_v23.json").write_text(
        json.dumps(res_v23, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Frozen v3 (stateless, enable_avatar_lock=False)
    rec_v3_sl = P0Recognizer(roi_profile=roi, catalog=catalog, enable_avatar_lock=False)
    res_v3_sl = evaluate_dataset(
        ann_path,
        lambda f, idx, ts, vid: rec_v3_sl.recognize(f, frame_index=idx, timestamp_sec=ts, source_id=vid),
        split="test",
    )
    (out_dir / "eval_holdout_new2_v3_stateless.json").write_text(
        json.dumps(res_v3_sl, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Frozen v3 (avatar-lock, enable_avatar_lock=True)
    rec_v3_lk = P0Recognizer(roi_profile=roi, catalog=catalog, enable_avatar_lock=True)
    res_v3_lk = evaluate_dataset(
        ann_path,
        lambda f, idx, ts, vid: rec_v3_lk.recognize(f, frame_index=idx, timestamp_sec=ts, source_id=vid),
        split="test",
    )
    (out_dir / "eval_holdout_new2_v3_lock.json").write_text(
        json.dumps(res_v3_lk, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. Frozen v3 (avatar-lock) + Strictly Causal Tracker (past-only, no backfill, per-video reset)
    rec_v3_c = P0Recognizer(roi_profile=roi, catalog=catalog, enable_avatar_lock=True)
    trackers: dict[str, CausalGameStateTracker] = {}

    def predict_causal(frame, idx: int, ts: float, vid: str) -> P0Observation:
        obs = rec_v3_c.recognize(frame, frame_index=idx, timestamp_sec=ts, source_id=vid)
        if vid not in trackers:
            trackers[vid] = CausalGameStateTracker()
        snap = trackers[vid].update(obs)
        return obs.model_copy(
            update={
                "stage": snap.stage,
                "gold": snap.gold,
                "level": snap.level,
                "hp": snap.hp,
            }
        )

    res_v3_causal = evaluate_dataset(ann_path, predict_causal, split="test")
    (out_dir / "eval_holdout_new2_v3_causal.json").write_text(
        json.dumps(res_v3_causal, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Print concise summary table
    for label, res in [
        ("v2.3_baseline", res_v23),
        ("v3_stateless", res_v3_sl),
        ("v3_avatar_lock", res_v3_lk),
        ("v3_causal", res_v3_causal),
    ]:
        m = res["metrics"]
        p = res["performance"]
        print(f"\n=== {label} (N={res['num_frames']}, infer P50={p['latency_p50_ms']}ms, P95={p['latency_p95_ms']}ms, read+infer P95={p['read_plus_infer_p95_ms']}ms) ===")
        for k in ["stage", "gold", "level", "hp", "shop_slot", "shop_visible_champ", "shop_empty", "shop_occluded", "shop_all5", "shop_all5_strict_visible"]:
            f = m[k]
            print(f"  {k:26s}: {f['correct']:3d}/{f['total']:3d} ({f['accuracy']*100:6.2f}%)  rej={f['rejected']:2d} ({f['rejection_rate']*100:5.2f}%)  err={f['wrong']:2d} ({f['error_rate']*100:5.2f}%)  excl={f['excluded']:3d}")
        for auth, am in res["per_author_metrics"].items():
            print(f"  -- Author [{auth}]:")
            for k in ["stage", "gold", "level", "hp", "shop_visible_champ", "shop_empty", "shop_occluded", "shop_all5_strict_visible"]:
                f = am[k]
                print(f"     {k:24s}: {f['correct']:3d}/{f['total']:3d} ({f['accuracy']*100:6.2f}%)  rej={f['rejected']:2d}  err={f['wrong']:2d}  excl={f['excluded']:3d}")


if __name__ == "__main__":
    main()
