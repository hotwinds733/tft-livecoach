"""Integration tests for the Video Analysis & ROI Studio FastAPI app (Task 2)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import ROIRect
from tft_livecoach.studio.app import create_studio_app
from tft_livecoach.vision.p0_recognizer import P0Recognizer


def test_studio_endpoints_with_synthetic_mp4(tmp_path: Path):
    # Create a tiny valid 5-frame 1280x720 MP4
    mp4_path = tmp_path / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, 10.0, (1280, 720))
    for i in range(5):
        frame = np.full((720, 1280, 3), 40 + i * 10, dtype=np.uint8)
        cv2.putText(frame, f"2-{i+1}", (510, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    roi_path = Path("configs/roi_profiles/cn_pc_16x9_s19.json")
    roi = ROIProfile.from_json(roi_path)
    cat = TFTCatalog(Path("data/static/ddragon"))
    rec = P0Recognizer(roi, cat)

    app = create_studio_app(
        video_path=mp4_path,
        roi_profile=roi,
        roi_save_path=tmp_path / "saved_roi.json",
        recognizer=rec,
        videos_dir=tmp_path,
        export_dir=tmp_path / "exports",
    )
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "TFT-LiveCoach" in r_home.text

    r_vids = client.get("/api/videos")
    assert r_vids.status_code == 200
    assert r_vids.json()["current"]["total_frames"] == 5

    r_img = client.get("/api/frame/0/image?overlay=true")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] == "image/jpeg"

    r_an = client.get("/api/frame/0/analyze?include_crops=true")
    assert r_an.status_code == 200
    body = r_an.json()
    assert "observation" in body and "crops" in body
    assert len(body["observation"]["shop"]) == 5

    r_ext = client.post("/api/extract", json={"start_sec": 0.0, "interval_sec": 0.2, "output_subdir": "ext"})
    assert r_ext.status_code == 200
    assert r_ext.json()["count"] >= 1

    r_exp = client.post("/api/export_causal", json={"start_sec": 0.0, "step_sec": 0.2, "output_filename": "out.json"})
    assert r_exp.status_code == 200
    assert Path(r_exp.json()["output_path"]).exists()
