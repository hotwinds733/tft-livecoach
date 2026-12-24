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
    """Interface stub for future Windows 11 live pure-pixel capture (deferred in Phase 1)."""

    def __init__(self, window_title: str = "League of Legends (TM) Client", target_fps: float = 10.0) -> None:
        self._window_title = window_title
        self._fps = target_fps

    @property
    def source_id(self) -> str:
        return f"win32:{self._window_title}"

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> Optional[int]:
        return None

    def read_next(self) -> Optional[FramePacket]:
        raise NotImplementedError(
            "WindowsCaptureSource is intentionally deferred in Phase 1. "
            "Use VideoSource or ImageSource for Mac/Linux video-driven development."
        )
