"""Normalized 16:9 ROI profile management, cropping, and visualization overlay."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from tft_livecoach.core.schemas import ROIRect


@dataclass(frozen=True)
class PixelBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


GROUP_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "p0_hud": (80, 220, 80),     # green
    "p0_shop": (255, 160, 40),   # cyan-blue
    "p1_traits": (200, 120, 255),
    "p1_items": (40, 165, 255),  # orange
    "p1_augments": (255, 80, 200),
    "p2_board": (180, 180, 180),
}


class ROIProfile:
    """Resolution-independent 16:9 normalized ROI profile."""

    def __init__(
        self,
        name: str,
        regions: Dict[str, ROIRect],
        reference_resolution: tuple[int, int] = (1920, 1080),
        notes: str = "",
    ) -> None:
        self.name = name
        self.regions = regions
        self.reference_resolution = reference_resolution
        self.notes = notes

    @classmethod
    def from_json(cls, path: str | Path) -> "ROIProfile":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        regions = {k: ROIRect(**v) for k, v in raw.get("regions", {}).items()}
        ref = tuple(raw.get("reference_resolution", [1920, 1080]))
        return cls(
            name=raw.get("name", p.stem),
            regions=regions,
            reference_resolution=(int(ref[0]), int(ref[1])),
            notes=raw.get("notes", ""),
        )

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "reference_resolution": list(self.reference_resolution),
            "notes": self.notes,
            "regions": {k: v.model_dump() for k, v in self.regions.items()},
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @staticmethod
    def compute_virtual_16x9_viewport(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Compute inscribed 16:9 viewport (vx, vy, vw, vh) for non-16:9 screens."""
        target_ratio = 16.0 / 9.0
        actual_ratio = frame_w / max(frame_h, 1)
        if abs(actual_ratio - target_ratio) < 0.015:
            return (0, 0, frame_w, frame_h)
        if actual_ratio > target_ratio:
            # Pillarboxed (ultrawide)
            vw = int(round(frame_h * target_ratio))
            vx = (frame_w - vw) // 2
            return (vx, 0, vw, frame_h)
        # Letterboxed (16:10 / 4:3)
        vh = int(round(frame_w / target_ratio))
        vy = (frame_h - vh) // 2
        return (0, vy, frame_w, vh)

    def to_pixel_box(self, key: str, frame_w: int, frame_h: int, dx_norm: float = 0.0) -> PixelBox:
        rect = self.regions[key]
        vx, vy, vw, vh = self.compute_virtual_16x9_viewport(frame_w, frame_h)
        x1 = max(0, min(frame_w - 1, int(round(vx + (rect.x + dx_norm) * vw))))
        y1 = max(0, min(frame_h - 1, int(round(vy + rect.y * vh))))
        x2 = max(x1 + 1, min(frame_w, int(round(vx + (rect.x + rect.w + dx_norm) * vw))))
        y2 = max(y1 + 1, min(frame_h, int(round(vy + (rect.y + rect.h) * vh))))
        return PixelBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def crop(self, frame_bgr: np.ndarray, key: str, dx_norm: float = 0.0) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        box = self.to_pixel_box(key, w, h, dx_norm=dx_norm)
        return frame_bgr[box.y1 : box.y2, box.x1 : box.x2].copy()

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        keys: Optional[list[str]] = None,
        annotations: Optional[dict[str, str]] = None,
    ) -> np.ndarray:
        """Render color-coded ROI bounding boxes & optional live recognition labels."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        target_keys = keys if keys is not None else list(self.regions.keys())
        for key in target_keys:
            if key not in self.regions:
                continue
            rect = self.regions[key]
            box = self.to_pixel_box(key, w, h)
            color = GROUP_COLORS_BGR.get(rect.group, (255, 255, 0))
            cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, 2)
            tag = key
            if annotations and key in annotations:
                tag = f"{key}: {annotations[key]}"
            # ASCII-safe compact label directly on OpenCV frame
            cv2.putText(
                canvas,
                tag[:40],
                (box.x1, max(14, box.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                tag[:40],
                (box.x1, max(14, box.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )
        return canvas
