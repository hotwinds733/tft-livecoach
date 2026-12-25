"""Standalone Always-On-Top Companion Window launcher for Windows 11 (Edge WebView2 / App Mode)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Optional

import uvicorn

from tft_livecoach.live.companion_server import create_companion_app
from tft_livecoach.live.engine import LiveCoachEngine


def _wait_for_server(url: str, timeout_sec: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _launch_edge_app_fallback(url: str, width: int = 430, height: int = 960) -> Optional[subprocess.Popen]:
    """Open compact chromeless Edge/Chrome app window when pywebview is not installed."""
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and (shutil.which(exe) or (sys.platform == "win32" and __import__("os").path.exists(exe))):
            return subprocess.Popen(
                [exe, f"--app={url}", f"--window-size={width},{height}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    return None


def launch_companion(
    engine: LiveCoachEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8788,
    on_top: bool = True,
    open_window: bool = True,
    width: int = 430,
    height: int = 960,
) -> None:
    """Start LiveCoachEngine + local Companion HTTP server and open always-on-top side window."""
    app = create_companion_app(engine)
    url = f"http://{host}:{port}"

    engine.start()
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, name="tft-livecoach-http", daemon=True)
    srv_thread.start()

    _wait_for_server(f"{url}/api/live/state", timeout_sec=8.0)
    print(f"TFT-LiveCoach Companion running at {url} (on_top={on_top})", flush=True)

    try:
        if not open_window:
            while srv_thread.is_alive():
                time.sleep(0.5)
            return

        # 1. Preferred on Windows 11: native always-on-top Edge WebView2 window via pywebview
        try:
            import webview

            webview.create_window(
                title="TFT-LiveCoach · 云顶实时军师",
                url=url,
                width=width,
                height=height,
                on_top=on_top,
                resizable=True,
                background_color="#0b0f17",
            )
            webview.start()
            return
        except ImportError:
            pass

        # 2. Zero-dependency Windows 11 fallback: Edge/Chrome chromeless --app window
        proc = _launch_edge_app_fallback(url, width=width, height=height)
        if proc is not None:
            print("Opened compact Edge/Chrome app window (install `pywebview` for native always-on-top).", flush=True)
            proc.wait()
        else:
            print(f"Open {url} in your browser (Ctrl+C to stop).", flush=True)
            while srv_thread.is_alive():
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        engine.stop()
