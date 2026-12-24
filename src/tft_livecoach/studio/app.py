"""FastAPI backend for the cross-platform (Mac/Linux/Windows) Video Analysis & ROI Studio (Task 2)."""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from tft_livecoach.capture.frame_source import VideoSource
from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.coach.strategic_advisor import StrategicTextAdvisor
from tft_livecoach.coach.tactical_coach import TacticalCoach
from tft_livecoach.core.schemas import ObservationStatus, ROIRect
from tft_livecoach.state.board_tracker import CausalBoardTracker
from tft_livecoach.state.causal_tracker import CausalGameStateTracker
from tft_livecoach.vision.p0_recognizer import P0Recognizer
from tft_livecoach.vision.p1_recognizer import P1Recognizer
from tft_livecoach.vision.p2_recognizer import P2BoardRecognizer


class StudioState:
    def __init__(
        self,
        video_path: Optional[Path],
        roi_profile: ROIProfile,
        roi_save_path: Path,
        recognizer: P0Recognizer,
        videos_dir: Path,
        export_dir: Path,
        p1_recognizer: Optional[P1Recognizer] = None,
        p2_recognizer: Optional[P2BoardRecognizer] = None,
        coach: Optional[TacticalCoach] = None,
        strategic_advisor: Optional[StrategicTextAdvisor] = None,
    ) -> None:
        self.lock = threading.Lock()
        self.roi_profile = roi_profile
        self.roi_save_path = roi_save_path
        self.recognizer = recognizer
        self.p1_recognizer = p1_recognizer or P1Recognizer(
            roi_profile=roi_profile,
            catalog=recognizer.catalog,
            ocr=recognizer.ocr,
            enable_dirty_roi_cache=False,
        )
        self.p2_recognizer = p2_recognizer or P2BoardRecognizer(
            roi_profile=roi_profile,
            catalog=recognizer.catalog,
            p1_recognizer=self.p1_recognizer,
        )
        self.p0_tracker = CausalGameStateTracker()
        self.board_tracker = CausalBoardTracker(catalog=recognizer.catalog)
        self._last_analyzed_ts: float = -1.0
        self.coach = coach or TacticalCoach(ddragon_dir=recognizer.catalog.ddragon_dir)
        self.strategic_advisor = strategic_advisor or StrategicTextAdvisor()
        self._last_advice_bundle: Optional[tuple[Any, Any, Any]] = None
        self.videos_dir = videos_dir
        self.export_dir = export_dir
        self.source: Optional[VideoSource] = None
        if video_path and video_path.exists():
            self.load_video(video_path)

    def load_video(self, video_path: Path) -> dict[str, Any]:
        with self.lock:
            if self.source is not None:
                self.source.close()
            self.source = VideoSource(video_path)
            self.p0_tracker.reset()
            self.board_tracker.reset()
            self.strategic_advisor.reset_match()
            self._last_analyzed_ts = -1.0
            self._last_advice_bundle = None
            w, h = self.source.dimensions
            return {
                "path": str(self.source.path),
                "name": self.source.source_id,
                "fps": self.source.fps,
                "total_frames": self.source.total_frames,
                "duration_sec": round(self.source.duration_sec, 3),
                "width": w,
                "height": h,
            }


def _encode_jpg_b64(img_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class LoadVideoReq(BaseModel):
    path: str


class UpdateROIReq(BaseModel):
    key: str
    rect: ROIRect


class ExtractFramesReq(BaseModel):
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    interval_sec: float = 5.0
    output_subdir: str = "extracted"


class ExportCausalReq(BaseModel):
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    step_sec: float = 2.0
    output_filename: str = "causal_export.json"


def create_studio_app(
    video_path: Optional[Path],
    roi_profile: ROIProfile,
    roi_save_path: Path,
    recognizer: P0Recognizer,
    videos_dir: Path,
    export_dir: Path,
) -> FastAPI:
    app = FastAPI(title="TFT-LiveCoach Video Analysis Studio (Phase 1)")
    state = StudioState(
        video_path=video_path,
        roi_profile=roi_profile,
        roi_save_path=roi_save_path,
        recognizer=recognizer,
        videos_dir=videos_dir,
        export_dir=export_dir,
    )
    html_path = Path(__file__).parent / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/videos")
    def list_videos() -> dict[str, Any]:
        files = []
        if state.videos_dir.exists():
            for p in sorted(state.videos_dir.glob("*.mp4")):
                files.append({"name": p.name, "path": str(p), "size_mb": round(p.stat().st_size / 1e6, 1)})
        current = None
        if state.source is not None:
            w, h = state.source.dimensions
            current = {
                "path": str(state.source.path),
                "name": state.source.source_id,
                "fps": state.source.fps,
                "total_frames": state.source.total_frames,
                "duration_sec": round(state.source.duration_sec, 3),
                "width": w,
                "height": h,
            }
        return {"videos": files, "current": current}

    @app.post("/api/videos/load")
    def load_video(req: LoadVideoReq) -> dict[str, Any]:
        p = Path(req.path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Video not found: {req.path}")
        return state.load_video(p)

    @app.get("/api/rois")
    def get_rois() -> dict[str, Any]:
        return {
            "name": state.roi_profile.name,
            "reference_resolution": list(state.roi_profile.reference_resolution),
            "regions": {k: v.model_dump() for k, v in state.roi_profile.regions.items()},
        }

    @app.post("/api/rois/update")
    def update_roi(req: UpdateROIReq) -> dict[str, Any]:
        with state.lock:
            state.roi_profile.regions[req.key] = req.rect
            state.roi_profile.to_json(state.roi_save_path)
            state.recognizer.roi_profile = state.roi_profile
        return {"ok": True, "key": req.key, "rect": req.rect.model_dump(), "saved_to": str(state.roi_save_path)}

    @app.get("/api/frame/{frame_index}/image")
    def get_frame_image(
        frame_index: int,
        overlay: bool = Query(default=True),
    ) -> Response:
        with state.lock:
            if state.source is None:
                raise HTTPException(status_code=400, detail="No video loaded")
            pkt = state.source.seek(frame_index)
        if pkt is None:
            raise HTTPException(status_code=404, detail=f"Frame {frame_index} unreadable")
        img = state.roi_profile.draw_overlay(pkt.image_bgr) if overlay else pkt.image_bgr
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            raise HTTPException(status_code=500, detail="JPEG encoding failed")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    @app.get("/api/frame/{frame_index}/analyze")
    def analyze_frame(
        frame_index: int,
        include_crops: bool = Query(default=True),
        include_p1: bool = Query(default=True),
        include_p2: bool = Query(default=True),
    ) -> JSONResponse:
        with state.lock:
            if state.source is None:
                raise HTTPException(status_code=400, detail="No video loaded")
            pkt = state.source.seek(frame_index)
            if pkt is None:
                raise HTTPException(status_code=404, detail=f"Frame {frame_index} unreadable")
            obs = state.recognizer.recognize(
                pkt.image_bgr,
                frame_index=pkt.frame_index,
                timestamp_sec=pkt.timestamp_sec,
                source_id=pkt.source_id,
            )
            p1_obs = (
                state.p1_recognizer.recognize(
                    pkt.image_bgr,
                    frame_index=pkt.frame_index,
                    timestamp_sec=pkt.timestamp_sec,
                    source_id=pkt.source_id,
                )
                if include_p1
                else None
            )
            p2_obs = None
            if include_p2:
                active_traits = (
                    {
                        t.trait_name.strip()
                        for t in p1_obs.traits
                        if t.status != ObservationStatus.UNKNOWN and t.trait_name
                    }
                    if p1_obs is not None
                    else set()
                )
                raw_p2 = state.p2_recognizer.recognize(
                    pkt.image_bgr,
                    frame_index=pkt.frame_index,
                    timestamp_sec=pkt.timestamp_sec,
                    source_id=pkt.source_id,
                    augment_modal_open=bool(p1_obs and p1_obs.augment_modal_open),
                    extract_appearance=True,
                    active_traits=active_traits,
                )
                if pkt.timestamp_sec < state._last_analyzed_ts - 1e-6 or (
                    state._last_analyzed_ts >= 0 and (pkt.timestamp_sec - state._last_analyzed_ts) > 15.0
                ):
                    state.p0_tracker.reset()
                    state.board_tracker.reset()
                state._last_analyzed_ts = pkt.timestamp_sec
                p0_snap = state.p0_tracker.update(obs)
                p2_obs = state.board_tracker.update(raw_p2, p0_snap=p0_snap, p1_obs=p1_obs)
            advice = state.coach.advise(obs, p1_obs, p2_obs)
            state._last_advice_bundle = (advice, p1_obs, p2_obs)
            strategic_obs = None
            if advice.is_key_round and state.strategic_advisor.should_auto_trigger(advice.stage):
                strategic_obs = state.strategic_advisor.advise(advice, p1=p1_obs, p2=p2_obs, manual=False)
            elif state.strategic_advisor._last_advice is not None:
                strategic_obs = state.strategic_advisor._last_advice
            crops_b64: dict[str, str] = {}
            if include_crops:
                for key in state.roi_profile.regions:
                    if key.startswith(("stage", "gold", "level", "hp", "shop_slot_")):
                        crop_img = state.roi_profile.crop(pkt.image_bgr, key)
                        crops_b64[key] = _encode_jpg_b64(crop_img, quality=92)
        return JSONResponse(
            {
                "observation": obs.model_dump(),
                "p1": p1_obs.model_dump() if p1_obs is not None else None,
                "p2": p2_obs.model_dump() if p2_obs is not None else None,
                "advice": advice.model_dump(),
                "strategic": strategic_obs.model_dump() if strategic_obs is not None else None,
                "crops": crops_b64,
            }
        )

    @app.post("/api/frame/{frame_index}/strategic")
    def trigger_strategic_advice(frame_index: int, force_local: bool = Query(default=False)) -> JSONResponse:
        with state.lock:
            if state._last_advice_bundle is not None:
                advice, p1_obs, p2_obs = state._last_advice_bundle
            else:
                if state.source is None:
                    raise HTTPException(status_code=400, detail="No video loaded")
                pkt = state.source.seek(frame_index)
                if pkt is None:
                    raise HTTPException(status_code=404, detail=f"Frame {frame_index} unreadable")
                obs = state.recognizer.recognize(pkt.image_bgr, frame_index=pkt.frame_index, timestamp_sec=pkt.timestamp_sec, source_id=pkt.source_id)
                p1_obs = state.p1_recognizer.recognize(pkt.image_bgr, frame_index=pkt.frame_index, timestamp_sec=pkt.timestamp_sec, source_id=pkt.source_id)
                p2_obs = state.p2_recognizer.recognize(pkt.image_bgr, frame_index=pkt.frame_index, timestamp_sec=pkt.timestamp_sec, source_id=pkt.source_id)
                advice = state.coach.advise(obs, p1_obs, p2_obs)
            strategic_obs = state.strategic_advisor.advise(advice, p1=p1_obs, p2=p2_obs, manual=True, force_local=force_local)
        return JSONResponse(strategic_obs.model_dump())

    @app.post("/api/extract")
    def extract_frames(req: ExtractFramesReq) -> dict[str, Any]:
        with state.lock:
            if state.source is None:
                raise HTTPException(status_code=400, detail="No video loaded")
            out_dir = state.export_dir / req.output_subdir / state.source.path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            saved = []
            for pkt in state.source.iter_frames(
                step_sec=max(0.2, req.interval_sec),
                start_sec=req.start_sec,
                end_sec=req.end_sec,
            ):
                fn = out_dir / f"f{pkt.frame_index:06d}_{pkt.timestamp_sec:07.2f}s.jpg"
                cv2.imwrite(str(fn), pkt.image_bgr)
                saved.append({"frame_index": pkt.frame_index, "timestamp_sec": pkt.timestamp_sec, "file": str(fn)})
                if len(saved) >= 500:
                    break
        return {"ok": True, "count": len(saved), "output_dir": str(out_dir), "samples": saved[:10]}

    @app.post("/api/export_causal")
    def export_causal(req: ExportCausalReq) -> dict[str, Any]:
        with state.lock:
            if state.source is None:
                raise HTTPException(status_code=400, detail="No video loaded")
            tracker = CausalGameStateTracker()
            records = []
            for pkt in state.source.iter_frames(
                step_sec=max(0.2, req.step_sec),
                start_sec=req.start_sec,
                end_sec=req.end_sec,
            ):
                obs = state.recognizer.recognize(
                    pkt.image_bgr,
                    frame_index=pkt.frame_index,
                    timestamp_sec=pkt.timestamp_sec,
                    source_id=pkt.source_id,
                )
                snap = tracker.update(obs)
                records.append(snap.model_dump(exclude={"raw_observation"}))
            state.export_dir.mkdir(parents=True, exist_ok=True)
            out_path = state.export_dir / req.output_filename
            out_path.write_text(
                json.dumps(
                    {
                        "source": state.source.source_id,
                        "roi_profile": state.roi_profile.name,
                        "step_sec": req.step_sec,
                        "count": len(records),
                        "snapshots": records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return {"ok": True, "count": len(records), "output_path": str(out_path)}

    return app
