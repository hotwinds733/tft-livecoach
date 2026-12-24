"""Reproducible Blocker #3 continuous 1x real-time rapid-action stress benchmark."""
from __future__ import annotations

import json
from pathlib import Path

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.eval.realtime_bench import run_realtime_clip, score_realtime_events
from tft_livecoach.vision.p0_recognizer import P0Recognizer


def main() -> None:
    import hashlib

    root = Path(__file__).resolve().parents[1]
    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    catalog = TFTCatalog(root / "data/static/ddragon")
    rec_sha = hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer.py").read_bytes()).hexdigest()
    rec = P0Recognizer(roi_profile=roi, catalog=catalog, enable_avatar_lock=True, enable_dirty_roi_cache=True)

    video_path = root / "data/videos/qitu_1_BV1gyUszFE1s.mp4"
    result = run_realtime_clip(
        video_path=video_path,
        recognizer=rec,
        start_sec=548.0,
        end_sec=616.0,
        target_process_hz=4.0,
        realtime_pace=True,
        max_queue_size=2,
        confirm_frames=2,
    )
    result["recognizer_sha256"] = rec_sha
    result["enable_dirty_roi_cache"] = True

    out_path = root / "data/exports/realtime_stress_qitu_548_616.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # If GT event file exists, score immediately
    gt_path = root / "data/annotations/realtime_stress_qitu_548_616_events.json"
    if gt_path.exists():
        gt_events = json.load(gt_path.open("r", encoding="utf-8"))
        scores = score_realtime_events(gt_events, result["events"])
        score_out = root / "data/exports/realtime_stress_qitu_548_616_scores.json"
        score_out.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Event scores:", json.dumps(scores, ensure_ascii=False, indent=2))

    print(
        f"Done 1x clip ({result['clip_duration_sec']}s in wall={result['actual_wall_sec']}s): "
        f"produced={result['produced_frames']}, processed={result['processed_frames']}, "
        f"dropped={result['dropped_frames']}, eff_hz={result['effective_process_hz']}, "
        f"e2e_P50={result['latency_breakdown_ms']['state_ready_e2e']['p50']}ms, "
        f"e2e_P95={result['latency_breakdown_ms']['state_ready_e2e']['p95']}ms, "
        f"timeouts(>500ms)={result['frames_over_500ms']}/{result['processed_frames']}, "
        f"events={result['event_count_total']}"
    )


if __name__ == "__main__":
    main()
