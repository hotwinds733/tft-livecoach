"""Reproducible Phase 1.2.1 continuous 1x 4.0Hz stress benchmark & cache equivalence check for frozen P0Recognizer v3.3."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.eval.realtime_bench import run_realtime_clip, score_realtime_events
from tft_livecoach.vision.p0_recognizer import P0Recognizer


def run_one(
    root: Path,
    tag: str,
    video_rel: str,
    start_sec: float,
    end_sec: float,
    gt_events_rel: str,
    rec_sha: str,
) -> dict:
    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    catalog = TFTCatalog(root / "data/static/ddragon")
    rec = P0Recognizer(
        roi_profile=roi,
        catalog=catalog,
        enable_avatar_lock=True,
        enable_dirty_roi_cache=True,
    )
    res = run_realtime_clip(
        video_path=root / video_rel,
        recognizer=rec,
        start_sec=start_sec,
        end_sec=end_sec,
        target_process_hz=4.0,
        realtime_pace=True,
        max_queue_size=2,
        confirm_frames=2,
    )
    res["recognizer_sha256"] = rec_sha
    res["recognizer_version"] = "v3.3"
    res["enable_dirty_roi_cache"] = True

    out_dir = root / "data/exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"realtime_stress_{tag}_v33.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    gt_path = root / gt_events_rel
    scores = None
    if gt_path.exists():
        gt_events = json.loads(gt_path.read_text(encoding="utf-8"))
        scores = score_realtime_events(gt_events, res["events"])
        scores["recognizer_sha256"] = rec_sha
        scores["recognizer_version"] = "v3.3"
        scores["enable_dirty_roi_cache"] = True
        score_path = out_dir / f"realtime_stress_{tag}_v33_scores.json"
        score_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")

    lb = res["latency_breakdown_ms"]
    print(
        f"[{tag}] dur={res['clip_duration_sec']}s wall={res['actual_wall_sec']}s "
        f"prod={res['produced_frames']} proc={res['processed_frames']} drop={res['dropped_frames']} "
        f"hz={res['effective_process_hz']} | "
        f"infer P50={lb['infer']['p50']} P95={lb['infer']['p95']} | "
        f"queue P95={lb['queue']['p95']} | "
        f"e2e P50={lb['state_ready_e2e']['p50']} P95={lb['state_ready_e2e']['p95']} P99={lb['state_ready_e2e']['p99']} | "
        f">500ms={res['frames_over_500ms']}/{res['processed_frames']} events={res['event_count_total']}"
    )
    if scores:
        for et in ("refresh", "buy", "level_up", "hp_change"):
            s = scores[et]
            print(
                f"   {et:10s}: gt={s['gt_count']:2d} matched={s['detected_matched']:2d} miss={s['missed_count']:2d} "
                f"fp={s['false_positive_count']:2d} P50={s['delay_p50_ms']}ms P95={s['delay_p95_ms']}ms >500ms={s['timeout_gt_500ms_count']}"
            )
    return res


def run_cache_equivalence(root: Path, rec_sha: str) -> None:
    roi = ROIProfile.from_json(root / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(root / "data/static/ddragon")
    report = {"recognizer_sha256": rec_sha, "recognizer_version": "v3.3", "clips": {}}
    for tag, vrel, s0, s1 in [
        ("qitu_548_616", "data/videos/qitu_1_BV1gyUszFE1s.mp4", 548.0, 616.0),
        ("tmeng_1960_2020", "data/videos/tmeng_1_BV1GsUUzcEay.mp4", 1960.0, 2020.0),
    ]:
        r_on = P0Recognizer(roi_profile=roi, catalog=cat, enable_avatar_lock=True, enable_dirty_roi_cache=True)
        r_off = P0Recognizer(roi_profile=roi, catalog=cat, enable_avatar_lock=True, enable_dirty_roi_cache=False)
        res_on = run_realtime_clip(root / vrel, r_on, s0, s1, target_process_hz=4.0, realtime_pace=False, max_queue_size=0, confirm_frames=2)
        res_off = run_realtime_clip(root / vrel, r_off, s0, s1, target_process_hz=4.0, realtime_pace=False, max_queue_size=0, confirm_frames=2)
        assert len(res_on["frames"]) == len(res_off["frames"])
        n = len(res_on["frames"])
        agree = {k: 0 for k in ("stage", "gold", "level", "hp", "shop_all5")}
        diffs = []
        for fa, fb in zip(res_on["frames"], res_off["frames"]):
            for k in ("stage", "gold", "level", "hp"):
                if fa[k] == fb[k]:
                    agree[k] += 1
                else:
                    diffs.append({"ts": fa["video_ts"], "field": k, "cache_on": fa[k], "cache_off": fb[k]})
            if fa["shop"] == fb["shop"]:
                agree["shop_all5"] += 1
            else:
                diffs.append({"ts": fa["video_ts"], "field": "shop", "cache_on": fa["shop"], "cache_off": fb["shop"]})
        report["clips"][tag] = {
            "num_frames": n,
            "agreement": {k: f"{v}/{n} ({v/n*100:.2f}%)" for k, v in agree.items()},
            "infer_p50_cache_on_ms": res_on["latency_breakdown_ms"]["infer"]["p50"],
            "infer_p50_cache_off_ms": res_off["latency_breakdown_ms"]["infer"]["p50"],
            "infer_p95_cache_on_ms": res_on["latency_breakdown_ms"]["infer"]["p95"],
            "infer_p95_cache_off_ms": res_off["latency_breakdown_ms"]["infer"]["p95"],
            "num_diffs": len(diffs),
            "sample_diffs": diffs[:15],
        }
        print(f"[cache_eq {tag}] {report['clips'][tag]['agreement']} | diffs={len(diffs)}")
    (root / "data/exports/dirty_roi_cache_equivalence_v33.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rec_sha = hashlib.sha256((root / "src/tft_livecoach/vision/p0_recognizer.py").read_bytes()).hexdigest()
    print(f"Frozen v3.3 recognizer SHA-256: {rec_sha}")

    targets = sys.argv[1:] if len(sys.argv) > 1 else ["qitu", "tmeng", "cache_eq"]
    clips = {
        "qitu": (
            "qitu_548_616",
            "data/videos/qitu_1_BV1gyUszFE1s.mp4",
            548.0,
            616.0,
            "data/annotations/realtime_stress_qitu_548_616_events.json",
        ),
        "tmeng": (
            "tmeng_1960_2020",
            "data/videos/tmeng_1_BV1GsUUzcEay.mp4",
            1960.0,
            2020.0,
            "data/annotations/realtime_stress_tmeng_1960_2020_events.json",
        ),
    }
    for key in targets:
        if key == "cache_eq":
            run_cache_equivalence(root, rec_sha)
        else:
            tag, vrel, s0, s1, grel = clips[key]
            run_one(root, tag, vrel, s0, s1, grel, rec_sha)


if __name__ == "__main__":
    main()
