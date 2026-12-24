"""Reproducible Phase 1.2.1 zero-touch unseen holdout evaluation: v2.3 vs v3 vs v3.1 vs frozen v3.2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.eval.evaluator import evaluate_dataset
from tft_livecoach.vision.p0_recognizer import P0Recognizer as P0RecognizerV32
from tft_livecoach.vision.p0_recognizer_v23 import P0Recognizer as P0RecognizerV23
from tft_livecoach.vision.p0_recognizer_v3 import P0Recognizer as P0RecognizerV3
from tft_livecoach.vision.p0_recognizer_v31 import P0Recognizer as P0RecognizerV31


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ann_path = root / "data/annotations/test_holdout_v32_new1.json"
    out_dir = root / "data/exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    shas = {
        "v23": hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer_v23.py").read_bytes()).hexdigest(),
        "v3": hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer_v3.py").read_bytes()).hexdigest(),
        "v31": hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer_v31.py").read_bytes()).hexdigest(),
        "v32_frozen": hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer.py").read_bytes()).hexdigest(),
    }
    print(f"Frozen v3.2 SHA-256: {shas['v32_frozen']}")

    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    catalog = TFTCatalog(root / "data/static/ddragon")

    runs = [
        ("v23", P0RecognizerV23(roi_profile=roi, catalog=catalog)),
        ("v3", P0RecognizerV3(roi_profile=roi, catalog=catalog, enable_avatar_lock=True)),
        ("v31", P0RecognizerV31(roi_profile=roi, catalog=catalog, enable_avatar_lock=True, enable_dirty_roi_cache=False)),
        ("v32_frozen", P0RecognizerV32(roi_profile=roi, catalog=catalog, enable_avatar_lock=True, enable_dirty_roi_cache=False)),
    ]

    for tag, rec in runs:
        res = evaluate_dataset(
            ann_path,
            lambda f, idx, ts, vid, r=rec: r.recognize(f, frame_index=idx, timestamp_sec=ts, source_id=vid),
            split="test",
        )
        res["recognizer_sha256"] = shas[tag]
        res["recognizer_version"] = tag
        (out_dir / f"eval_holdout_v32_new1_{tag}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        m = res["metrics"]
        p = res["performance"]
        print(
            f"\n=== {tag} (N={res['num_frames']}, infer P50={p['latency_p50_ms']}ms, "
            f"P95={p['latency_p95_ms']}ms, read+infer P95={p['read_plus_infer_p95_ms']}ms) ==="
        )
        for k in [
            "stage",
            "gold",
            "level",
            "hp",
            "shop_slot",
            "shop_visible_champ",
            "shop_empty",
            "shop_occluded",
            "shop_all5",
            "shop_all5_strict_visible",
        ]:
            f = m[k]
            print(
                f"  {k:26s}: {f['correct']:3d}/{f['total']:3d} ({f['accuracy']*100:6.2f}%)  "
                f"rej={f['rejected']:2d}  err={f['wrong']:2d}  excl={f['excluded']:3d}"
            )


if __name__ == "__main__":
    main()
