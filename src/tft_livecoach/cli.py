"""CLI entrypoint for TFT-LiveCoach Phase 1 tools (sync, studio, replay, eval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from tft_livecoach.capture.frame_source import VideoSource
from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.eval.evaluator import evaluate_dataset
from tft_livecoach.state.causal_tracker import CausalGameStateTracker
from tft_livecoach.studio.app import create_studio_app
from tft_livecoach.vision.p0_recognizer import P0Recognizer


DEFAULT_DDRAGON_DIR = Path("data/static/ddragon")
DEFAULT_ROI_PROFILE = Path("configs/roi_profiles/cn_pc_16x9_s19.json")
DEFAULT_VIDEOS_DIR = Path("data/videos")
DEFAULT_EXPORT_DIR = Path("data/exports")


def cmd_sync_catalog(args: argparse.Namespace) -> None:
    cat = TFTCatalog.sync_from_ddragon(Path(args.output_dir), download_icons=args.icons)
    print(
        f"Synced Data Dragon {cat.patch_version}: "
        f"{len(cat.champions)} champions, {len(cat.traits)} traits, "
        f"{len(cat.items)} items, {len(cat.augments)} augments."
    )


def cmd_studio(args: argparse.Namespace) -> None:
    roi_path = Path(args.roi)
    roi_profile = ROIProfile.from_json(roi_path)
    catalog = TFTCatalog(Path(args.catalog_dir))
    recognizer = P0Recognizer(roi_profile=roi_profile, catalog=catalog)
    video_path = Path(args.video) if args.video else None
    app = create_studio_app(
        video_path=video_path,
        roi_profile=roi_profile,
        roi_save_path=Path(args.roi_save or roi_path),
        recognizer=recognizer,
        videos_dir=Path(args.videos_dir),
        export_dir=Path(args.export_dir),
    )
    print(f"Starting TFT-LiveCoach Studio at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_replay(args: argparse.Namespace) -> None:
    roi_profile = ROIProfile.from_json(Path(args.roi))
    catalog = TFTCatalog(Path(args.catalog_dir))
    recognizer = P0Recognizer(roi_profile=roi_profile, catalog=catalog)
    tracker = CausalGameStateTracker()

    records = []
    with VideoSource(args.video) as src:
        for pkt in src.iter_frames(
            step_sec=args.step_sec,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
            realtime_pace=args.realtime,
        ):
            obs = recognizer.recognize(
                pkt.image_bgr,
                frame_index=pkt.frame_index,
                timestamp_sec=pkt.timestamp_sec,
                source_id=pkt.source_id,
            )
            snap = tracker.update(obs)
            records.append(snap.model_dump(exclude={"raw_observation"}))
            if args.verbose:
                shop_str = ", ".join(
                    s.champion_name if s.champion_name else s.state.value for s in snap.shop
                )
                print(
                    f"[{pkt.timestamp_sec:7.2f}s] stage={snap.stage.value}({snap.stage.status.value[0]}) "
                    f"gold={snap.gold.value} lv={snap.level.value} hp={snap.hp.value} "
                    f"shop=[{shop_str}] ({obs.latency_ms:.1f}ms)"
                )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "video": str(args.video),
                "roi_profile": roi_profile.name,
                "step_sec": args.step_sec,
                "realtime_pace": args.realtime,
                "count": len(records),
                "snapshots": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(records)} causal snapshots to {out_path}")


def cmd_eval(args: argparse.Namespace) -> None:
    roi_profile = ROIProfile.from_json(Path(args.roi))
    catalog = TFTCatalog(Path(args.catalog_dir))
    recognizer = P0Recognizer(roi_profile=roi_profile, catalog=catalog)

    report = evaluate_dataset(
        annotations_path=Path(args.annotations),
        predict_fn=lambda img, idx, ts, sid: recognizer.recognize(img, idx, ts, sid),
        split=args.split,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "metrics"}, ensure_ascii=False, indent=2))
    print("\n--- Metrics Summary ---")
    for name, m in report["metrics"].items():
        print(
            f"{name:10s}: acc={m['accuracy']*100:6.2f}% | "
            f"rej={m['rejection_rate']*100:5.2f}% | "
            f"err={m['error_rate']*100:5.2f}% | "
            f"N={m['total']}"
        )


def cmd_live(args: argparse.Namespace) -> None:
    from tft_livecoach.capture.frame_source import WindowsCaptureSource
    from tft_livecoach.live.desktop_window import launch_companion
    from tft_livecoach.live.engine import LiveCoachEngine

    roi_profile = ROIProfile.from_json(Path(args.roi))
    catalog = TFTCatalog(Path(args.catalog_dir))
    if args.demo_video:
        source = VideoSource(args.demo_video)
    else:
        source = WindowsCaptureSource(
            window_title=args.window_title,
            target_fps=args.fps,
            monitor_index=args.monitor,
        )
    engine = LiveCoachEngine(
        source=source,
        roi_profile=roi_profile,
        catalog=catalog,
        target_hz=args.fps,
        ocr_threads=args.ocr_threads,
    )
    launch_companion(
        engine,
        host=args.host,
        port=args.port,
        on_top=not args.no_on_top,
        open_window=not args.no_window,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tft-livecoach", description="TFT-LiveCoach CLI (Live Win11 Companion & Studio)")
    sub = p.add_subparsers(dest="command", required=True)

    p_live = sub.add_parser("live", help="Launch Windows 11 live capture + standalone always-on-top Companion")
    p_live.add_argument("--window-title", default="League of Legends (TM) Client", help="Target game window title")
    p_live.add_argument("--monitor", type=int, default=1, help="Fallback monitor index (1=primary)")
    p_live.add_argument("--fps", type=float, default=2.5, help="Live perception rate in Hz (default: 2.5)")
    p_live.add_argument("--ocr-threads", type=int, default=2)
    p_live.add_argument("--roi", default=str(DEFAULT_ROI_PROFILE))
    p_live.add_argument("--catalog-dir", default=str(DEFAULT_DDRAGON_DIR))
    p_live.add_argument("--demo-video", default=None, help="Optional local MP4 replay for testing Companion UI without LoL")
    p_live.add_argument("--host", default="127.0.0.1")
    p_live.add_argument("--port", type=int, default=8788)
    p_live.add_argument("--no-on-top", action="store_true", help="Disable always-on-top window flag")
    p_live.add_argument("--no-window", action="store_true", help="Run HTTP server only without opening desktop window")
    p_live.set_defaults(func=cmd_live)

    p_sync = sub.add_parser("sync-catalog", help="Sync latest Riot Data Dragon zh_CN catalog")
    p_sync.add_argument("--output-dir", default=str(DEFAULT_DDRAGON_DIR))
    p_sync.add_argument("--icons", action="store_true", help="Also download champion splash tiles")
    p_sync.set_defaults(func=cmd_sync_catalog)

    p_st = sub.add_parser("studio", help="Launch browser-based Video Analysis & ROI Studio")
    p_st.add_argument("--video", default=None, help="Initial local MP4 video path")
    p_st.add_argument("--roi", default=str(DEFAULT_ROI_PROFILE))
    p_st.add_argument("--roi-save", default=None)
    p_st.add_argument("--catalog-dir", default=str(DEFAULT_DDRAGON_DIR))
    p_st.add_argument("--videos-dir", default=str(DEFAULT_VIDEOS_DIR))
    p_st.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    p_st.set_defaults(func=cmd_studio)

    p_rep = sub.add_parser("replay", help="Run strictly causal replay simulation on a local MP4")
    p_rep.add_argument("--video", required=True)
    p_rep.add_argument("--roi", default=str(DEFAULT_ROI_PROFILE))
    p_rep.add_argument("--catalog-dir", default=str(DEFAULT_DDRAGON_DIR))
    p_rep.add_argument("--step-sec", type=float, default=2.0)
    p_rep.add_argument("--start-sec", type=float, default=0.0)
    p_rep.add_argument("--end-sec", type=float, default=None)
    p_rep.add_argument("--realtime", action="store_true", help="Pace playback at real 1x speed")
    p_rep.add_argument("--verbose", action="store_true")
    p_rep.add_argument("--output", default="data/exports/replay_causal.json")
    p_rep.set_defaults(func=cmd_replay)

    p_ev = sub.add_parser("eval", help="Evaluate P0 recognition on independent labeled dataset")
    p_ev.add_argument("--annotations", required=True)
    p_ev.add_argument("--split", default="test", choices=["dev", "test"])
    p_ev.add_argument("--base-dir", default=None)
    p_ev.add_argument("--roi", default=str(DEFAULT_ROI_PROFILE))
    p_ev.add_argument("--catalog-dir", default=str(DEFAULT_DDRAGON_DIR))
    p_ev.add_argument("--output", default="data/exports/eval_report.json")
    p_ev.set_defaults(func=cmd_eval)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
