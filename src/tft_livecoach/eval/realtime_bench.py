"""Continuous 1x real-time playback & event-latency benchmark (Codex Blocker #3).

Explicitly separates:
- Frame decode/read latency (`read_ms`)
- Producer-to-consumer queue wait (`queue_ms`) and dropped frames under load
- P0 visual recognition latency (`infer_ms`)
- Causal confirmation latency (`confirm_ms`, including multi-frame wait without backfilling)
- Backend `state_ready` stop point (UI rendering is NOT measured in headless remote Linux)

Evaluates event-level detection (refresh, buy, level_up, hp_change) with:
- Ground-truth event count, missed events (漏检), false positives (误报)
- Change-to-correct-state P50 / P95 latency (ms) and >500ms timeout counts.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import psutil

from tft_livecoach.capture.frame_source import FramePacket, VideoSource
from tft_livecoach.core.schemas import CausalStateSnapshot, P0Observation
from tft_livecoach.state.causal_tracker import CausalGameStateTracker
from tft_livecoach.vision.p0_recognizer import P0Recognizer


@dataclass
class QueuedFrame:
    packet: FramePacket
    read_ms: float
    enqueued_wall: float


def run_realtime_clip(
    video_path: str | Path,
    recognizer: P0Recognizer,
    start_sec: float,
    end_sec: float,
    target_process_hz: float = 4.0,
    realtime_pace: bool = True,
    max_queue_size: int = 2,
    confirm_frames: int = 2,
) -> dict[str, Any]:
    """Play a continuous clip at 1x real speed through threaded read -> queue -> infer -> causal confirm."""
    recognizer.reset_tracking()
    tracker = CausalGameStateTracker(confirm_frames=confirm_frames)

    frame_q: queue.Queue[Optional[QueuedFrame]] = queue.Queue(maxsize=max_queue_size)
    dropped_frames = 0
    produced_frames = 0
    prod_lock = threading.Lock()

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    rss_mb: list[float] = []

    def _producer() -> None:
        nonlocal dropped_frames, produced_frames
        step_sec = 1.0 / max(target_process_hz, 0.5)
        try:
            with VideoSource(video_path) as src:
                fps = src.fps or 30.0
                start_idx = max(0, int(round(start_sec * fps)))
                end_idx = min((src.total_frames or 1) - 1, int(round(end_sec * fps)))

                wall_origin = time.perf_counter()
                # Seek once to clip start, then read sequentially as true continuous playback
                first_pkt = src.seek(start_idx)
                if first_pkt is None:
                    return
                stream_pos = start_idx
                sample_k = 0
                cur_idx = start_idx
                while cur_idx <= end_idx:
                    target_rel_sec = (cur_idx - start_idx) / fps
                    if realtime_pace:
                        now_rel = time.perf_counter() - wall_origin
                        if target_rel_sec > now_rel:
                            time.sleep(target_rel_sec - now_rel)

                    t_r0 = time.perf_counter()
                    if cur_idx == start_idx and first_pkt is not None:
                        pkt = first_pkt
                        first_pkt = None
                    else:
                        pkt = None
                        while stream_pos < cur_idx:
                            pkt = src.read_next()
                            stream_pos += 1
                            if pkt is None:
                                break
                    read_ms = (time.perf_counter() - t_r0) * 1000.0
                    if pkt is None:
                        break

                    item = QueuedFrame(packet=pkt, read_ms=read_ms, enqueued_wall=time.perf_counter())
                    with prod_lock:
                        produced_frames += 1
                        if frame_q.full():
                            try:
                                frame_q.get_nowait()
                                dropped_frames += 1
                            except queue.Empty:
                                pass
                        frame_q.put(item)
                    sample_k += 1
                    cur_idx = start_idx + int(round(sample_k * step_sec * fps))
        finally:
            frame_q.put(None)

    wall_start = time.perf_counter()
    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    frame_logs: list[dict[str, Any]] = []
    event_logs: list[dict[str, Any]] = []
    read_list: list[float] = []
    queue_list: list[float] = []
    infer_list: list[float] = []
    confirm_list: list[float] = []
    e2e_list: list[float] = []

    while True:
        item = frame_q.get()
        if item is None:
            break
        t_deq = time.perf_counter()
        queue_ms = (t_deq - item.enqueued_wall) * 1000.0
        pkt = item.packet

        t_i0 = time.perf_counter()
        obs: P0Observation = recognizer.recognize(
            pkt.image_bgr,
            frame_index=pkt.frame_index,
            timestamp_sec=pkt.timestamp_sec,
            source_id=pkt.source_id,
        )
        infer_ms = (time.perf_counter() - t_i0) * 1000.0

        t_c0 = time.perf_counter()
        snap: CausalStateSnapshot = tracker.update(obs)
        confirm_ms = (time.perf_counter() - t_c0) * 1000.0

        e2e_ms = item.read_ms + queue_ms + infer_ms + confirm_ms
        read_list.append(item.read_ms)
        queue_list.append(queue_ms)
        infer_list.append(infer_ms)
        confirm_list.append(confirm_ms)
        e2e_list.append(e2e_ms)
        rss_mb.append(proc.memory_info().rss / (1024**2))

        shop_names = [
            ("EMPTY" if s.state.value == "empty_or_bought" else (s.champion_name or "UNKNOWN"))
            if s.state.value != "unknown"
            else "UNKNOWN"
            for s in snap.shop
        ]
        frame_logs.append(
            {
                "video_ts": pkt.timestamp_sec,
                "frame_index": pkt.frame_index,
                "read_ms": round(item.read_ms, 2),
                "queue_ms": round(queue_ms, 2),
                "infer_ms": round(infer_ms, 2),
                "confirm_ms": round(confirm_ms, 2),
                "state_ready_ms": round(e2e_ms, 2),
                "timeout_gt_500ms": e2e_ms > 500.0,
                "stage": snap.stage.value,
                "stage_status": snap.stage.status.value,
                "gold": snap.gold.value,
                "level": snap.level.value,
                "hp": snap.hp.value,
                "hp_status": snap.hp.status.value,
                "shop": shop_names,
                "actions": [a.model_dump() for a in snap.inferred_actions],
            }
        )
        for act in snap.inferred_actions:
            event_logs.append(
                {
                    "video_ts": pkt.timestamp_sec,
                    "frame_index": pkt.frame_index,
                    "action_type": act.action_type,
                    "details": act.details,
                    "state_ready_ms": round(e2e_ms, 2),
                }
            )

    prod_thread.join(timeout=5.0)
    wall_elapsed = max(time.perf_counter() - wall_start, 1e-6)
    cpu_pct = proc.cpu_percent(interval=None)

    def _stats(arr: list[float]) -> dict[str, float]:
        if not arr:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
        a = np.array(arr, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2),
        }

    timeouts = sum(1 for x in e2e_list if x > 500.0)
    return {
        "video": str(video_path),
        "clip_start_sec": start_sec,
        "clip_end_sec": end_sec,
        "clip_duration_sec": round(end_sec - start_sec, 2),
        "realtime_pace": realtime_pace,
        "target_process_hz": target_process_hz,
        "actual_wall_sec": round(wall_elapsed, 2),
        "produced_frames": produced_frames,
        "processed_frames": len(frame_logs),
        "dropped_frames": dropped_frames,
        "effective_process_hz": round(len(frame_logs) / wall_elapsed, 2),
        "timing_stop_point": "backend_state_ready (read + queue + infer + causal_confirm; UI paint NOT measured on headless Linux)",
        "latency_breakdown_ms": {
            "read": _stats(read_list),
            "queue": _stats(queue_list),
            "infer": _stats(infer_list),
            "confirm": _stats(confirm_list),
            "state_ready_e2e": _stats(e2e_list),
        },
        "frames_over_500ms": timeouts,
        "frames_over_500ms_rate": round(timeouts / max(len(e2e_list), 1), 4),
        "rss_peak_mb": round(float(max(rss_mb)), 1) if rss_mb else 0.0,
        "process_cpu_percent": round(cpu_pct, 1),
        "event_count_total": len(event_logs),
        "events": event_logs,
        "frames": frame_logs,
    }


def score_realtime_events(
    gt_events: list[dict[str, Any]],
    detected_events: list[dict[str, Any]],
    match_window_sec: float = 2.5,
) -> dict[str, Any]:
    """Match detected causal events strictly at/after GT change onset using minimum-cost slot-aware matching."""
    import re

    types = ["refresh", "buy", "level_up", "hp_change"]
    summary: dict[str, Any] = {}
    for etype in types:
        gts = sorted([e for e in gt_events if e["action_type"] == etype], key=lambda x: x["onset_sec"])
        dets = sorted([e for e in detected_events if e["action_type"] == etype], key=lambda x: x["video_ts"])

        # Build all causally valid candidate (gt_idx, det_idx) pairs and match globally by lowest cost
        # so a single missed event (e.g. sub-250ms buy before refresh) never causes an off-by-one cascade.
        candidates: list[tuple[int, float, int, int]] = []
        for gi, ge in enumerate(gts):
            onset = float(ge["onset_sec"])
            gt_slot: Optional[int] = None
            if etype == "buy":
                m = re.search(r"slot\s*(\d)", str(ge.get("details", "")))
                if m:
                    gt_slot = int(m.group(1))
            for di, de in enumerate(dets):
                dt = float(de["video_ts"]) - onset
                if not (-0.05 <= dt <= match_window_sec):
                    continue
                slot_mismatch = 0
                if etype == "buy" and gt_slot is not None:
                    det_details = de.get("details")
                    det_slot = det_details.get("slot") if isinstance(det_details, dict) else None
                    if det_slot is not None and int(det_slot) != gt_slot:
                        # Different slot: do not match across slots if separated in time
                        if dt > 0.60:
                            continue
                        slot_mismatch = 1
                candidates.append((slot_mismatch, max(0.0, dt), gi, di))

        candidates.sort(key=lambda x: (x[0], x[1]))
        matched_gt: dict[int, int] = {}
        used_det: set[int] = set()
        for _, _, gi, di in candidates:
            if gi in matched_gt or di in used_det:
                continue
            matched_gt[gi] = di
            used_det.add(di)

        latencies_ms: list[float] = []
        missed: list[dict[str, Any]] = []
        timeouts: list[dict[str, Any]] = []
        for gi, ge in enumerate(gts):
            onset = float(ge["onset_sec"])
            if gi not in matched_gt:
                missed.append(ge)
                continue
            de = dets[matched_gt[gi]]
            total_delay_ms = max(0.0, (float(de["video_ts"]) - onset) * 1000.0) + float(de["state_ready_ms"])
            latencies_ms.append(total_delay_ms)
            if total_delay_ms > 500.0:
                timeouts.append(
                    {"onset_sec": onset, "detected_ts": de["video_ts"], "delay_ms": round(total_delay_ms, 1)}
                )

        false_positives = [dets[i] for i in range(len(dets)) if i not in used_det]
        arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([], dtype=np.float64)
        summary[etype] = {
            "gt_count": len(gts),
            "detected_matched": len(latencies_ms),
            "missed_count": len(missed),
            "false_positive_count": len(false_positives),
            "delay_p50_ms": round(float(np.percentile(arr, 50)), 1) if arr.size else None,
            "delay_p95_ms": round(float(np.percentile(arr, 95)), 1) if arr.size else None,
            "timeout_gt_500ms_count": len(timeouts),
            "timeouts": timeouts,
            "missed_samples": missed,
            "fp_samples": false_positives[:10],
        }
    return summary
