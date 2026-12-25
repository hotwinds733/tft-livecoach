"""Unified FrameSource interface decoupling video files, images, and future Windows capture."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """Single decoded BGR frame with strict monotonic timestamp metadata."""

    image_bgr: np.ndarray
    frame_index: int
    timestamp_sec: float
    source_id: str
    width: int
    height: int


class FrameSource(ABC):
    """Abstract frame source shared by VideoSource, ImageSource, and WindowsCaptureSource."""

    @property
    @abstractmethod
    def source_id(self) -> str:
        ...

    @property
    @abstractmethod
    def fps(self) -> float:
        ...

    @property
    @abstractmethod
    def total_frames(self) -> Optional[int]:
        ...

    @abstractmethod
    def read_next(self) -> Optional[FramePacket]:
        """Read next frame sequentially in strict causal order."""
        ...

    def seek(self, frame_index: int) -> Optional[FramePacket]:
        """Random access seek (supported for offline video/image analysis tools)."""
        raise NotImplementedError(f"{type(self).__name__} does not support random seek.")

    def iter_frames(
        self,
        step_sec: Optional[float] = None,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        realtime_pace: bool = False,
    ) -> Iterator[FramePacket]:
        """Iterate frames strictly forward in time (causal streaming)."""
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class VideoSource(FrameSource):
    """Local MP4/MKV video reader for Phase 1 video-driven development & replay."""

    def __init__(self, video_path: str | Path) -> None:
        self.path = Path(video_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video via OpenCV: {self.path}")
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._cursor = 0

    @property
    def source_id(self) -> str:
        return self.path.name

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> Optional[int]:
        return self._total

    @property
    def duration_sec(self) -> float:
        return self._total / self._fps if self._fps > 0 else 0.0

    @property
    def dimensions(self) -> tuple[int, int]:
        return (self._width, self._height)

    def read_next(self) -> Optional[FramePacket]:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        idx = self._cursor
        self._cursor += 1
        ts = idx / self._fps if self._fps > 0 else 0.0
        h, w = frame.shape[:2]
        return FramePacket(
            image_bgr=frame,
            frame_index=idx,
            timestamp_sec=round(ts, 4),
            source_id=self.source_id,
            width=w,
            height=h,
        )

    def seek(self, frame_index: int) -> Optional[FramePacket]:
        clamped = max(0, min(frame_index, max(self._total - 1, 0)))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._cursor = clamped + 1
        ts = clamped / self._fps if self._fps > 0 else 0.0
        h, w = frame.shape[:2]
        return FramePacket(
            image_bgr=frame,
            frame_index=clamped,
            timestamp_sec=round(ts, 4),
            source_id=self.source_id,
            width=w,
            height=h,
        )

    def seek_time(self, timestamp_sec: float) -> Optional[FramePacket]:
        idx = int(round(max(0.0, timestamp_sec) * self._fps))
        return self.seek(idx)

    def iter_frames(
        self,
        step_sec: Optional[float] = None,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        realtime_pace: bool = False,
    ) -> Iterator[FramePacket]:
        """Stream frames strictly forward in time (optional fixed interval or realtime pacing)."""
        start_idx = max(0, int(round(start_sec * self._fps)))
        end_idx = (
            min(self._total - 1, int(round(end_sec * self._fps)))
            if end_sec is not None
            else max(self._total - 1, 0)
        )
        step_frames = max(1, int(round(step_sec * self._fps))) if step_sec else 1

        wall_start = time.perf_counter()
        cur_idx = start_idx
        while cur_idx <= end_idx:
            pkt = self.seek(cur_idx)
            if pkt is None:
                break
            if realtime_pace:
                target_elapsed = pkt.timestamp_sec - start_sec
                actual_elapsed = time.perf_counter() - wall_start
                if target_elapsed > actual_elapsed:
                    time.sleep(target_elapsed - actual_elapsed)
            yield pkt
            cur_idx += step_frames

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class ImageSource(FrameSource):
    """Single image or sorted directory of PNG/JPG frames for deterministic debugging."""

    def __init__(self, path: str | Path, virtual_fps: float = 1.0) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Image path not found: {p}")
        if p.is_dir():
            self._files = sorted(
                [x for x in p.iterdir() if x.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
            )
        else:
            self._files = [p]
        if not self._files:
            raise ValueError(f"No image files found in: {p}")
        self._source_id = p.name
        self._fps = virtual_fps
        self._cursor = 0

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> Optional[int]:
        return len(self._files)

    def read_next(self) -> Optional[FramePacket]:
        if self._cursor >= len(self._files):
            return None
        pkt = self.seek(self._cursor)
        self._cursor += 1
        return pkt

    def seek(self, frame_index: int) -> Optional[FramePacket]:
        if frame_index < 0 or frame_index >= len(self._files):
            return None
        fp = self._files[frame_index]
        img = cv2.imread(str(fp))
        if img is None:
            return None
        h, w = img.shape[:2]
        return FramePacket(
            image_bgr=img,
            frame_index=frame_index,
            timestamp_sec=round(frame_index / max(self._fps, 1e-6), 4),
            source_id=fp.name,
            width=w,
            height=h,
        )

    def iter_frames(
        self,
        step_sec: Optional[float] = None,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        realtime_pace: bool = False,
    ) -> Iterator[FramePacket]:
        for idx in range(len(self._files)):
            pkt = self.seek(idx)
            if pkt is None:
                continue
            if pkt.timestamp_sec < start_sec:
                continue
            if end_sec is not None and pkt.timestamp_sec > end_sec:
                break
            yield pkt


class WindowsCaptureSource(FrameSource):
    """Pure-pixel read-only Windows 11 game-window capture via Win32 geometry + mss.

    Strict compliance guarantees:
    - Uses ONLY standard OS desktop capture (`mss`) and read-only window geometry (`user32`).
    - NEVER calls `OpenProcess`, `ReadProcessMemory`, DirectX hooks, or mouse/keyboard APIs.
    - Automatically sets Per-Monitor-V2 DPI awareness on Windows 11 so 125%/150% scaling
      never shifts 16:9 ROI coordinates.
    """

    DEFAULT_TITLE_KEYWORDS: tuple[str, ...] = (
        "League of Legends (TM) Client",
        "英雄联盟",
        "League of Legends",
    )

    def __init__(
        self,
        window_title: str = "League of Legends (TM) Client",
        target_fps: float = 3.0,
        monitor_index: int = 1,
        fallback_to_monitor: bool = True,
        grab_fn: Optional[object] = None,
    ) -> None:
        self._window_title = window_title
        self._fps = max(0.5, float(target_fps))
        self._monitor_index = max(1, int(monitor_index))
        self._fallback_to_monitor = fallback_to_monitor
        self._grab_fn = grab_fn  # Optional callable() -> Optional[np.ndarray] for cross-platform testing
        self._sct = None
        self._frame_index = 0
        self._start_mono = time.monotonic()
        self._last_window_rect: Optional[dict[str, int]] = None
        self._window_found: bool = False
        self._matched_title: str = ""
        self._dpi_initialized: bool = False

    @property
    def source_id(self) -> str:
        return f"win32:{self._matched_title or self._window_title}"

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> Optional[int]:
        return None

    @property
    def window_found(self) -> bool:
        return self._window_found

    @property
    def last_window_rect(self) -> Optional[dict[str, int]]:
        return dict(self._last_window_rect) if self._last_window_rect else None

    def _init_win32_dpi(self) -> None:
        if self._dpi_initialized:
            return
        self._dpi_initialized = True
        import sys

        if sys.platform != "win32":
            return
        try:
            import ctypes

            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                import ctypes

                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def _locate_win32_client_rect(self) -> Optional[dict[str, int]]:
        """Read-only lookup of the CN/Global LoL/TFT game client area in physical screen pixels."""
        import sys

        if sys.platform != "win32":
            return None
        self._init_win32_dpi()

        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        keywords = [self._window_title] + [k for k in self.DEFAULT_TITLE_KEYWORDS if k != self._window_title]
        found_hwnd: list[tuple[int, str]] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
            for kw in keywords:
                if kw and kw.lower() in title.lower():
                    found_hwnd.append((hwnd, title))
                    return False
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not found_hwnd:
            self._window_found = False
            return None

        hwnd, matched_title = found_hwnd[0]
        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            self._window_found = False
            return None
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width < 640 or height < 360:
            self._window_found = False
            return None

        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        self._window_found = True
        self._matched_title = matched_title
        return {"left": int(pt.x), "top": int(pt.y), "width": width, "height": height}

    def _ensure_mss(self):
        if self._sct is None:
            import sys

            if sys.platform != "win32":
                raise RuntimeError(
                    "WindowsCaptureSource requires Windows 11 (win32) with `mss` installed. "
                    "On Mac/Linux, use VideoSource (`--demo-video`) or pass a custom `grab_fn`."
                )
            try:
                import mss
            except ImportError as exc:
                raise RuntimeError(
                    "Missing `mss` package for Windows screen capture. Install with `pip install mss`."
                ) from exc
            self._sct = mss.mss()
        return self._sct

    def read_next(self) -> Optional[FramePacket]:
        if self._grab_fn is not None:
            img_bgr = self._grab_fn()
            if img_bgr is None:
                return None
            self._window_found = True
        else:
            sct = self._ensure_mss()
            rect = self._locate_win32_client_rect()
            if rect is None:
                if not self._fallback_to_monitor:
                    return None
                monitors = sct.monitors
                mon_idx = min(self._monitor_index, len(monitors) - 1)
                rect = dict(monitors[mon_idx])
            self._last_window_rect = rect
            raw = sct.grab(rect)
            # mss returns BGRA -> strip alpha to BGR (zero-copy view -> contiguous copy)
            img_bgr = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[:, :, :3])

        h, w = img_bgr.shape[:2]
        idx = self._frame_index
        self._frame_index += 1
        ts = round(time.monotonic() - self._start_mono, 4)
        return FramePacket(
            image_bgr=img_bgr,
            frame_index=idx,
            timestamp_sec=ts,
            source_id=self.source_id,
            width=w,
            height=h,
        )

    def iter_frames(
        self,
        step_sec: Optional[float] = None,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        realtime_pace: bool = True,
    ) -> Iterator[FramePacket]:
        interval = step_sec if (step_sec is not None and step_sec > 0) else (1.0 / self._fps)
        while True:
            t0 = time.monotonic()
            pkt = self.read_next()
            if pkt is not None:
                if end_sec is not None and pkt.timestamp_sec > end_sec:
                    break
                yield pkt
            if realtime_pace:
                rem = interval - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

