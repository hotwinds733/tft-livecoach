"""Local FastAPI server backing the standalone always-on-top TFT-LiveCoach Companion Window."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from tft_livecoach.live.engine import LiveCoachEngine


class OverrideReq(BaseModel):
    field: str
    value: Optional[Any] = None


def create_companion_app(engine: LiveCoachEngine) -> FastAPI:
    """Build lightweight local read-only Companion API around a running LiveCoachEngine."""
    app = FastAPI(title="TFT-LiveCoach Companion (Phase 5)")
    html_path = Path(__file__).parent / "companion.html"

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/live/state")
    def live_state() -> JSONResponse:
        return JSONResponse(engine.get_snapshot())

    @app.post("/api/live/strategic")
    def trigger_strategic(force_local: bool = Query(default=False)) -> JSONResponse:
        res = engine.trigger_strategic(force_local=force_local)
        return JSONResponse(res or {"summary": "等待首帧识别完成后生成战略建议...", "bullets": [], "source": "local_fallback"})

    @app.post("/api/live/reset")
    def reset_match() -> dict[str, Any]:
        engine.reset_match()
        return {"ok": True}

    @app.post("/api/live/pause")
    def toggle_pause() -> dict[str, Any]:
        paused = engine.toggle_pause()
        return {"ok": True, "paused": paused}

    @app.post("/api/live/override")
    def set_override(req: OverrideReq) -> dict[str, Any]:
        overrides = engine.set_manual_override(req.field, req.value)
        return {"ok": True, "overrides": overrides}

    return app
