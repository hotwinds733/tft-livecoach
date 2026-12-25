"""Phase 5 tests for WindowsCaptureSource, LiveCoachEngine, and standalone Companion Server."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tft_livecoach.capture.frame_source import WindowsCaptureSource
from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.live.companion_server import create_companion_app
from tft_livecoach.live.engine import LiveCoachEngine

ROOT = Path(__file__).resolve().parents[1]


def test_live_companion_end_to_end_with_real_pc_frames() -> None:
    fp_combat = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s22_t1018.png"
    fp_prep = ROOT / "data/annotations/frames_holdout_v33/fanta_1_s24_t1100.png"
    if not (fp_combat.exists() and fp_prep.exists()):
        pytest.skip("Real fanta PC frames not present")

    frames = [cv2.imread(str(fp_combat)), cv2.imread(str(fp_prep))]
    idx = {"i": 0}

    def _grab():
        f = frames[min(idx["i"], len(frames) - 1)]
        idx["i"] += 1
        return f

    roi = ROIProfile.from_json(ROOT / "configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(ROOT / "data/static/ddragon")
    src = WindowsCaptureSource(window_title="英雄联盟", target_fps=2.5, grab_fn=_grab)
    engine = LiveCoachEngine(source=src, roi_profile=roi, catalog=cat, target_hz=2.5)

    # Step 1: combat frame captures opponent scout summary
    snap1 = engine.step_once()
    assert snap1 is not None
    assert snap1["status"]["ticks"] == 1
    assert snap1["p2"]["phase"] == "combat"
    assert snap1["p2"]["scout_summary"] is not None

    # Step 2: prep frame produces full P0 + P1 + P2 + Top-3 comp routes + counter-scout positioning!
    snap2 = engine.step_once()
    assert snap2 is not None
    assert snap2["status"]["ticks"] == 2
    assert snap2["p2"]["phase"] == "prep"
    assert len(snap2["advice"]["comp_routes"]) == 3
    assert snap2["advice"]["comp_routes"][0]["comp_id"] == "s19_guofeng_95_xayah_leesin"
    assert snap2["advice"]["positioning_advice"]["scout_basis"] == "combat_snapshot"

    # Companion HTTP API test
    app = create_companion_app(engine)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "TFT-LiveCoach" in r_html.text

    r_state = client.get("/api/live/state")
    assert r_state.status_code == 200
    assert r_state.json()["status"]["ticks"] == 2

    r_strat = client.post("/api/live/strategic?force_local=true")
    assert r_strat.status_code == 200
    assert len(r_strat.json()["bullets"]) >= 2

    # Manual user override test
    r_ovr = client.post("/api/live/override", json={"field": "gold", "value": 55})
    assert r_ovr.status_code == 200
    assert r_ovr.json()["overrides"]["gold"] == 55
    snap3 = engine.step_once()
    assert snap3["p0"]["gold"]["value"] == 55

    # Pause & Reset endpoints
    r_pause = client.post("/api/live/pause")
    assert r_pause.status_code == 200 and r_pause.json()["paused"] is True
    r_reset = client.post("/api/live/reset")
    assert r_reset.status_code == 200
    assert client.get("/api/live/state").json()["status"]["ticks"] == 0
