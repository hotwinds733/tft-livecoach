"""Extract stratified frames across full matches for independent dev/test annotation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from tft_livecoach.capture.frame_source import VideoSource


def extract_stratified_frames(
    video_path: Path,
    video_id: str,
    author: str,
    split: str,
    out_dir: Path,
    num_samples: int = 25,
    margin_start_sec: float = 20.0,
    margin_end_sec: float = 20.0,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with VideoSource(video_path) as src:
        dur = src.duration_sec
        usable_start = min(margin_start_sec, dur * 0.05)
        usable_end = max(usable_start + 10.0, dur - margin_end_sec)
        step = (usable_end - usable_start) / max(num_samples - 1, 1)
        for i in range(num_samples):
            ts = round(usable_start + i * step, 2)
            pkt = src.seek_time(ts)
            if pkt is None:
                continue
            fname = f"{video_id}_s{i:02d}_t{int(ts):04d}.jpg"
            fpath = out_dir / fname
            cv2.imwrite(str(fpath), pkt.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            rows.append(
                {
                    "split": split,
                    "video_id": video_id,
                    "author": author,
                    "frame_index": pkt.frame_index,
                    "timestamp_sec": pkt.timestamp_sec,
                    "image_path": str(fpath.relative_to(Path("data/annotations"))),
                }
            )
    return rows


if __name__ == "__main__":
    print("Helper module ready for stratified frame extraction.")
