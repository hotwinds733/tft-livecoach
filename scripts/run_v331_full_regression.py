"""Reproducible Phase 1.2.1 full 11-author (445-frame) regression suite for frozen P0Recognizer v3.3.1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.eval.evaluator import evaluate_dataset
from tft_livecoach.vision.p0_recognizer import P0Recognizer


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data/exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    rec_sha = hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer.py").read_bytes()).hexdigest()
    print(f"v3.3.1 recognizer SHA-256: {rec_sha}")

    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(root / "data/static/ddragon")
    rec = P0Recognizer(roi_profile=roi, catalog=cat, enable_avatar_lock=True, enable_dirty_roi_cache=False)

    sets = [
        ("reg_dev_20", "data/annotations/dev_honglian.json", "dev"),
        ("reg_val_50", "data/annotations/p0_ground_truth.json", "test"),
        ("reg_shendu_25", "data/annotations/test_holdout_shendu.json", "test"),
        ("reg_qitu_shoutuge_100", "data/annotations/test_holdout_v3_new2.json", "test"),
        ("reg_tmeng_xianggu_100", "data/annotations/test_holdout_v31_new2.json", "test"),
        ("reg_charlie_50", "data/annotations/test_holdout_v32_new1.json", "test"),
        ("reg_xingcha_fanta_100", "data/annotations/test_holdout_v33_new2.json", "test"),
    ]
    for tag, ap, sp in sets:
        rec.reset_tracking()
        res = evaluate_dataset(
            root / ap,
            lambda f, idx, ts, vid: rec.recognize(f, frame_index=idx, timestamp_sec=ts, source_id=vid),
            split=sp,
        )
        res["recognizer_sha256"] = rec_sha
        res["recognizer_version"] = "v3.3.1"
        (out_dir / f"eval_v331_{tag}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        m = res["metrics"]
        p = res["performance"]
        print(
            f"{tag:24s} N={res['num_frames']:3d} | "
            f"stg={m['stage']['correct']}/{m['stage']['total']} "
            f"gld={m['gold']['correct']}/{m['gold']['total']} "
            f"lvl={m['level']['correct']}/{m['level']['total']} "
            f"hp={m['hp']['correct']}/{m['hp']['total']}(rej={m['hp']['rejected']},err={m['hp']['wrong']}) | "
            f"vis={m['shop_visible_champ']['correct']}/{m['shop_visible_champ']['total']}(rej={m['shop_visible_champ']['rejected']},err={m['shop_visible_champ']['wrong']}) "
            f"emp={m['shop_empty']['correct']}/{m['shop_empty']['total']}(rej={m['shop_empty']['rejected']},err={m['shop_empty']['wrong']}) "
            f"occ={m['shop_occluded']['correct']}/{m['shop_occluded']['total']}(fp={m['shop_occluded']['wrong']}) "
            f"all5v={m['shop_all5_strict_visible']['correct']}/{m['shop_all5_strict_visible']['total']} | "
            f"P50={p['latency_p50_ms']}ms P95={p['latency_p95_ms']}ms"
        )


if __name__ == "__main__":
    main()
