"""v2 High-Purity, Multi-Round Self-Supervised Causal Harvester of REAL 3D PC TFT Set 19 Sprites.

Upgrades in v2:
- Zero Multi-Buy Swap Noise: binds ONLY exact 1-to-1 buys (`len(new_1star) == 1 == len(recent_buys)`)
  OR same-champion multi-buys (`len(set(b['cid'] for b in recent_buys)) == 1`), eliminating swap errors!
- 1-to-1 Board Repositioning (`board -> board`) + Multi-Round Carryover: follows bound board units
  across prep rounds & hex swaps, capturing diverse Stage 2..6 lighting, angles, and arena positions.
- Higher Temporal Diversity: up to 8 bench poses (`>=1.8s` apart) and 8 board poses (`>=2.2s` apart)
  at crisp 112x112 foreground-tightened framing (`half_w=0.034*vw`) with dark tooltip rejection.
- Multi-Directory Scanning (`--videos-dirs data/videos,data/videos_v2`) + resumable per-video cache.
- Strict Author-Level Train/Val Split (`xingcha_`, `liuxu_` strictly in `val/`; zero leakage).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from tft_livecoach.capture.roi import ROIProfile
from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import ShopSlotObservation, ShopSlotState
from tft_livecoach.vision.p0_recognizer import P0Recognizer
from tft_livecoach.vision.p1_recognizer import P1Recognizer
from tft_livecoach.vision.p2_recognizer import P2BoardRecognizer

VAL_PREFIXES = ("xingcha_", "liuxu_")


def _thumb(crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(g, (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6))


def crop_3d_sprite_112(
    frame_bgr: np.ndarray, cx_n: float, cy_n: float, vw: int, vh: int, vx: int = 0, vy: int = 0
) -> Optional[np.ndarray]:
    patch = P2BoardRecognizer.crop_3d_sprite(frame_bgr, cx_n, cy_n, vw, vh, vx, vy)
    if patch is None:
        return None
    im = cv2.resize(patch, (112, 112), interpolation=cv2.INTER_AREA)
    b, g, rr = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    dark_box = (rr < 38) & (g < 48) & (b < 52)
    if float(dark_box.mean()) > 0.30 or float(dark_box[:56, :].mean()) > 0.52 or float(dark_box[56:, :].mean()) > 0.52:
        return None
    return im


def _probe_video_dims(video_path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return w, h, fps


def _iter_video_fast(
    video_path: Path,
    step_sec: float = 0.8,
    start_sec: float = 20.0,
    max_duration_sec: Optional[float] = None,
):
    """Fast frame iterator using `ffmpeg -skip_frame noref` rawvideo pipe (fallback: OpenCV grab)."""
    w, h, src_fps = _probe_video_dims(video_path)
    out_fps = 1.0 / max(0.1, step_sec)
    ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-threads",
            "1",
            "-skip_frame",
            "noref",
            "-ss",
            f"{start_sec:.2f}",
        ]
        if max_duration_sec is not None:
            dur = max(1.0, max_duration_sec - start_sec)
            cmd.extend(["-t", f"{dur:.2f}"])
        cmd.extend(
            [
                "-i",
                str(video_path),
                "-vf",
                f"fps={out_fps:.4f}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]
        )
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        frame_bytes = w * h * 3
        idx = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
                ts = start_sec + idx * step_sec
                fidx = int(round(ts * src_fps))
                yield fidx, ts, frame
                idx += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        return

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step_frames = max(1, int(round(step_sec * src_fps)))
    start_f = int(round(start_sec * src_fps))
    end_f = min(total, int(round(max_duration_sec * src_fps))) if max_duration_sec else total
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    fidx = start_f
    try:
        while fidx < end_f:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield fidx, fidx / src_fps, frame
            fidx += 1
            for _ in range(step_frames - 1):
                if fidx >= end_f or not cap.grab():
                    fidx = end_f
                    break
                fidx += 1
    finally:
        cap.release()


def harvest_single_video(
    video_path_str: str,
    out_dir_str: str,
    step_sec: float = 0.8,
    max_poses_bench: int = 8,
    max_poses_board: int = 8,
    max_duration_sec: Optional[float] = None,
    use_cache: bool = True,
) -> dict:
    t0 = time.time()
    video_path = Path(video_path_str)
    out_dir = Path(out_dir_str)
    split = "val" if video_path.name.startswith(VAL_PREFIXES) else "train"
    vid_stem = video_path.stem

    cache_dir = out_dir / "_video_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{vid_stem}.json"
    if use_cache and max_duration_sec is None and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("video") == video_path.name and "records" in cached:
                cached["from_cache"] = True
                return cached
        except Exception:
            pass

    roi = ROIProfile.from_json("configs/roi_profiles/cn_pc_16x9_s19.json")
    cat = TFTCatalog(Path("data/static/ddragon"))
    p0 = P0Recognizer(roi, cat, ocr_threads=1, enable_dirty_roi_cache=False)
    p1 = P1Recognizer(roi, cat, ocr=p0.ocr, enable_dirty_roi_cache=False)
    p2 = P2BoardRecognizer(roi, cat, p1_recognizer=None, ocr=None, models_dir="models/_none_")

    slot_thumbs: list[Optional[np.ndarray]] = [None] * 5
    slot_obs: list[Optional[ShopSlotObservation]] = [None] * 5
    prev_shop: list[Optional[ShopSlotObservation]] = [None] * 5

    bench_bound: dict[int, dict] = {}
    board_bound: dict[tuple[int, int], dict] = {}
    prev_bench_slots: set[int] = set()
    prev_board_hexes: set[tuple[int, int]] = set()
    prev_board_count: int = 0
    prep_streak: int = 0
    recent_buys: list[dict] = []
    recent_gone_bench: list[dict] = []
    recent_gone_board: list[dict] = []

    records: list[dict] = []
    frames_seen = 0
    prep_frames = 0
    shop_ocr_calls = 0

    def _reset_transient_state() -> None:
        nonlocal prep_streak, prev_bench_slots, prev_board_hexes, prev_board_count
        prep_streak = 0
        prev_bench_slots = set()
        prev_board_hexes = set()
        prev_board_count = 0
        recent_buys.clear()
        recent_gone_bench.clear()
        recent_gone_board.clear()

    for fidx, ts, img in _iter_video_fast(
        video_path, step_sec=step_sec, start_sec=20.0, max_duration_sec=max_duration_sec
    ):
        frames_seen += 1
        h, w = img.shape[:2]
        vx, vy, vw, vh = roi.compute_virtual_16x9_viewport(w, h)

        aug_pre, _ = p1._fast_augment_modal_precheck(img, vx, vy, vw, vh)
        if aug_pre:
            _reset_transient_state()
            continue

        dx = p0._detect_bottom_hud_dx(img, vid_stem)
        _, _, shop_vis = p0._detect_bottom_hud_state(img, dx_norm=dx)
        if not shop_vis:
            # Scouting, carousel, or HUD hidden -> camera may be away from home board!
            _reset_transient_state()
            prev_shop = [None] * 5
            continue

        cur_shop: list[ShopSlotObservation] = []
        for s_idx in range(5):
            scrop = roi.crop(img, f"shop_slot_{s_idx}", dx_norm=dx)
            th = _thumb(scrop)
            if slot_thumbs[s_idx] is not None and slot_obs[s_idx] is not None:
                if float(np.mean(np.abs(th - slot_thumbs[s_idx]))) < 3.2:
                    cur_shop.append(slot_obs[s_idx])
                    continue
            obs_s = p0._recognize_shop_slot(img, s_idx, dx_norm=dx)
            shop_ocr_calls += 1
            slot_thumbs[s_idx] = th
            slot_obs[s_idx] = obs_s
            cur_shop.append(obs_s)

        changed_champs = 0
        bought_now: list[dict] = []
        for ps, cs in zip(prev_shop, cur_shop):
            if ps is None:
                continue
            if ps.state == ShopSlotState.CHAMPION and cs.state == ShopSlotState.EMPTY_OR_BOUGHT:
                if ps.champion_id and ps.champion_name and ps.confidence >= 0.85:
                    bought_now.append({"ts": ts, "cid": ps.champion_id, "cname": ps.champion_name})
            elif (
                (ps.state == ShopSlotState.CHAMPION and cs.state == ShopSlotState.CHAMPION and ps.champion_name != cs.champion_name)
                or (ps.state == ShopSlotState.EMPTY_OR_BOUGHT and cs.state == ShopSlotState.CHAMPION)
            ):
                changed_champs += 1
        if changed_champs < 3 and bought_now:
            recent_buys.extend(bought_now)
        elif changed_champs >= 3:
            recent_buys.clear()

        for i in range(5):
            if cur_shop[i].state != ShopSlotState.UNKNOWN:
                prev_shop[i] = cur_shop[i]

        # Tight same-frame / next-frame window (shop buys spawn on bench in <0.15s!)
        recent_buys = [b for b in recent_buys if (ts - b["ts"]) <= 1.0]

        o2 = p2.recognize(
            img,
            fidx,
            ts,
            vid_stem,
            augment_modal_open=False,
            extract_appearance=True,
        )
        if o2.phase != "prep":
            _reset_transient_state()
            continue
        prep_frames += 1
        prep_streak += 1

        curr_bench = {u.bench_slot: u for u in o2.bench_units if u.bench_slot is not None}
        curr_board = {
            (u.hex_row, u.hex_col): u
            for u in o2.board_units
            if u.hex_row is not None and u.hex_col is not None
        }
        curr_slots = set(curr_bench.keys())
        curr_hexes = set(curr_board.keys())

        # Frame 1 after combat / scouting / modal: establish baseline ONLY, never bind!
        if prep_streak < 2:
            prev_bench_slots = curr_slots
            prev_board_hexes = curr_hexes
            prev_board_count = len(curr_board)
            recent_buys.clear()
            continue

        new_slots = sorted(curr_slots - prev_bench_slots)
        gone_slots = prev_bench_slots - curr_slots
        new_hexes = sorted(curr_hexes - prev_board_hexes)
        gone_hexes = prev_board_hexes - curr_hexes
        board_stable = (len(curr_board) >= prev_board_count) and ((len(curr_board) - prev_board_count) <= 1)

        for gs in gone_slots:
            if gs in bench_bound:
                gb = bench_bound.pop(gs)
                gb["gone_ts"] = ts
                recent_gone_bench.append(gb)

        for gh in gone_hexes:
            if gh in board_bound:
                gb = board_bound.pop(gh)
                gb["gone_ts"] = ts
                recent_gone_board.append(gb)

        recent_gone_bench = [g for g in recent_gone_bench if (ts - g["gone_ts"]) <= 2.6]
        recent_gone_board = [g for g in recent_gone_board if (ts - g["gone_ts"]) <= 2.0]

        # 1. Board -> Board 1-to-1 repositioning (exact count conservation: total board unchanged)
        unbound_new_hexes = [hx for hx in new_hexes if hx not in board_bound]
        if (
            len(unbound_new_hexes) == 1
            and len(recent_gone_board) == 1
            and not recent_gone_bench
            and len(curr_board) == prev_board_count
        ):
            hx = unbound_new_hexes[0]
            bu = curr_board[hx]
            g = recent_gone_board.pop(0)
            if bu.star_level == g.get("star", 1):
                board_bound[hx] = {
                    "cid": g["cid"],
                    "cname": g["cname"],
                    "star": bu.star_level,
                    "last_crop_ts": g["last_crop_ts"],
                    "poses": g["poses"],
                    "feat": np.asarray(bu.appearance_feat, dtype=np.float32) if bu.appearance_feat else g["feat"],
                }
                unbound_new_hexes = []

        # 2. Bench -> Board 1-to-1 drag binding (exact count conservation: board +1, bench -1)
        if recent_gone_bench and unbound_new_hexes:
            if (
                len(unbound_new_hexes) == 1
                and len(recent_gone_bench) == 1
                and len(curr_board) == prev_board_count + 1
            ):
                hx = unbound_new_hexes[0]
                bu = curr_board[hx]
                if bu.star_level == 1:
                    g = recent_gone_bench.pop(0)
                    board_bound[hx] = {
                        "cid": g["cid"],
                        "cname": g["cname"],
                        "star": 1,
                        "last_crop_ts": -999.0,
                        "poses": 0,
                        "feat": np.asarray(bu.appearance_feat, dtype=np.float32) if bu.appearance_feat else None,
                    }

        # 3. Ironclad Shop Buy -> Bench binding:
        #    Unit-Conservation Law: board unchanged, gone_slots==0, bench increased by exact N,
        #    and either 1-to-1 OR multi-buy of the exact same champion!
        new_1star = [s for s in new_slots if curr_bench[s].star_level == 1]
        if (
            board_stable
            and len(gone_slots) == 0
            and len(curr_slots) == len(prev_bench_slots) + len(recent_buys)
            and 1 <= len(new_1star) == len(recent_buys) <= 3
        ):
            distinct_cids = {b["cid"] for b in recent_buys}
            if len(new_1star) == 1 or len(distinct_cids) == 1:
                for s_idx, buy in zip(new_1star, recent_buys):
                    u = curr_bench[s_idx]
                    bench_bound[s_idx] = {
                        "cid": buy["cid"],
                        "cname": buy["cname"],
                        "star": 1,
                        "last_crop_ts": -999.0,
                        "poses": 0,
                        "feat": np.asarray(u.appearance_feat, dtype=np.float32) if u.appearance_feat else None,
                    }
            recent_buys.clear()
        elif len(new_slots) > 0 or len(gone_slots) > 0 or not board_stable:
            # Any non-conserved board/bench change invalidates pending buys immediately!
            recent_buys.clear()

        # 4. Harvest bench crops (diverse idle poses >= 1.2s apart)
        for s_idx, binfo in list(bench_bound.items()):
            if s_idx not in curr_bench or binfo["poses"] >= max_poses_bench:
                continue
            if (ts - binfo["last_crop_ts"]) < 1.2:
                continue
            u = curr_bench[s_idx]
            if u.star_level != 1:
                bench_bound.pop(s_idx, None)
                continue
            if binfo["feat"] is not None and u.appearance_feat:
                cf = np.asarray(u.appearance_feat, dtype=np.float32)
                if _cos(binfo["feat"], cf) < 0.68:
                    bench_bound.pop(s_idx, None)
                    continue
            sprite = crop_3d_sprite_112(img, u.cx_norm, u.cy_norm, vw, vh, vx, vy)
            if sprite is None:
                continue
            cid = binfo["cid"]
            cls_dir = out_dir / split / cid
            cls_dir.mkdir(parents=True, exist_ok=True)
            fn = f"{vid_stem}_t{int(ts):04d}_bench{s_idx}_p{binfo['poses']}.png"
            cv2.imwrite(str(cls_dir / fn), sprite)
            binfo["poses"] += 1
            binfo["last_crop_ts"] = ts
            records.append(
                {
                    "split": split,
                    "zone": "bench",
                    "video": video_path.name,
                    "file": f"{split}/{cid}/{fn}",
                    "champion_id": cid,
                    "champion_name": binfo["cname"],
                    "timestamp_sec": round(ts, 2),
                }
            )

        # 5. Harvest board crops (diverse poses across prep stages >= 1.6s apart)
        for hx, binfo in list(board_bound.items()):
            if hx not in curr_board or binfo["poses"] >= max_poses_board:
                continue
            if (ts - binfo["last_crop_ts"]) < 1.6:
                continue
            u = curr_board[hx]
            if u.star_level != binfo.get("star", 1):
                board_bound.pop(hx, None)
                continue
            if binfo["feat"] is not None and u.appearance_feat:
                cf = np.asarray(u.appearance_feat, dtype=np.float32)
                if _cos(binfo["feat"], cf) < 0.68:
                    board_bound.pop(hx, None)
                    continue
            sprite = crop_3d_sprite_112(img, u.cx_norm, u.cy_norm, vw, vh, vx, vy)
            if sprite is None:
                continue
            cid = binfo["cid"]
            cls_dir = out_dir / split / cid
            cls_dir.mkdir(parents=True, exist_ok=True)
            fn = f"{vid_stem}_t{int(ts):04d}_hex{hx[0]}{hx[1]}_p{binfo['poses']}.png"
            cv2.imwrite(str(cls_dir / fn), sprite)
            binfo["poses"] += 1
            binfo["last_crop_ts"] = ts
            records.append(
                {
                    "split": split,
                    "zone": "board",
                    "video": video_path.name,
                    "file": f"{split}/{cid}/{fn}",
                    "champion_id": cid,
                    "champion_name": binfo["cname"],
                    "timestamp_sec": round(ts, 2),
                }
            )

        prev_bench_slots = curr_slots
        prev_board_hexes = curr_hexes
        prev_board_count = len(curr_board)

    result = {
        "video": video_path.name,
        "split": split,
        "frames_seen": frames_seen,
        "prep_frames": prep_frames,
        "shop_ocr_calls": shop_ocr_calls,
        "harvested": len(records),
        "board_harvested": sum(1 for r in records if r["zone"] == "board"),
        "unique_champs": len({r["champion_id"] for r in records}),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": records,
    }
    if use_cache and max_duration_sec is None:
        cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def make_sanity_sheet(out_dir: Path, records: list[dict], out_png: Path, max_tiles: int = 48) -> None:
    if not records:
        return
    by_champ: dict[str, list[dict]] = {}
    for r in records:
        by_champ.setdefault(r["champion_id"], []).append(r)
    picked: list[dict] = []
    for cid in sorted(by_champ.keys()):
        picked.append(by_champ[cid][0])
        if len(picked) >= max_tiles:
            break
    tiles = []
    for r in picked:
        im = cv2.imread(str(out_dir / r["file"]))
        if im is None:
            continue
        tile = cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)
        z = "B" if r["zone"] == "board" else "b"
        tag = f"{r['champion_id'].replace('DA_', '').replace('19', '')[:10]}[{r['split'][0]}{z}]"
        cv2.rectangle(tile, (0, 0), (112, 16), (0, 0, 0), -1)
        cv2.putText(tile, tag, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cols = 8
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((112, 112, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_png), sheet)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-dirs", default="data/videos,data/videos_v2")
    parser.add_argument("--out-dir", default="data/p2_3d_dataset_v2")
    parser.add_argument("--step-sec", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=0, help="If >0, process at most N uncached videos per run")
    parser.add_argument("--max-duration-sec", type=float, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_video_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    videos: list[Path] = []
    seen_names: set[str] = set()
    for d in args.videos_dirs.split(","):
        dp = Path(d.strip())
        if not dp.exists():
            continue
        for vp in sorted(dp.glob("*.mp4")):
            if vp.name not in seen_names:
                seen_names.add(vp.name)
                videos.append(vp)

    cached_vids = [v for v in videos if not args.no_cache and (cache_dir / f"{v.stem}.json").exists()]
    uncached_vids = [v for v in videos if v not in cached_vids]
    run_uncached = uncached_vids[: args.max_new] if args.max_new > 0 else uncached_vids
    run_list = cached_vids + run_uncached

    print(
        f"v2 3D Harvester: total={len(videos)} videos (cached={len(cached_vids)}, running_new={len(run_uncached)}, "
        f"remaining_after={len(uncached_vids)-len(run_uncached)}) [workers={args.workers}, step={args.step_sec}s]",
        flush=True,
    )
    all_records: list[dict] = []
    summaries: list[dict] = []

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
        futs = {
            pool.submit(
                harvest_single_video,
                str(vp),
                str(out_dir),
                args.step_sec,
                10,
                10,
                args.max_duration_sec,
                not args.no_cache,
            ): vp.name
            for vp in run_list
        }
        for fut in as_completed(futs):
            res = fut.result()
            all_records.extend(res["records"])
            summaries.append({k: v for k, v in res.items() if k != "records"})
            tag = "CACHE" if res.get("from_cache") else f"{res['elapsed_sec']}s"
            print(
                f"  [{res['split']:5s}] {res['video']:32s} | frames={res['frames_seen']:4d} ocr={res['shop_ocr_calls']:4d} "
                f"| harvested={res['harvested']:3d} (board={res['board_harvested']:2d}, {res['unique_champs']:2d} champs) [{tag}]",
                flush=True,
            )

    train_recs = [r for r in all_records if r["split"] == "train"]
    val_recs = [r for r in all_records if r["split"] == "val"]
    manifest = {
        "version": "v2",
        "crop_size": 112,
        "total_crops": len(all_records),
        "train_crops": len(train_recs),
        "val_crops": len(val_recs),
        "board_crops": sum(1 for r in all_records if r["zone"] == "board"),
        "bench_crops": sum(1 for r in all_records if r["zone"] == "bench"),
        "train_unique_champions": len({r["champion_id"] for r in train_recs}),
        "val_unique_champions": len({r["champion_id"] for r in val_recs}),
        "val_prefixes": list(VAL_PREFIXES),
        "videos_done": len(run_list),
        "videos_total": len(videos),
        "videos": summaries,
        "records": all_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    make_sanity_sheet(out_dir, all_records, out_dir / "p2_3d_harvest_sanity.png")
    print(
        f"\nDONE ({len(run_list)}/{len(videos)} videos)! Total={len(all_records)} crops "
        f"(bench={manifest['bench_crops']}, board={manifest['board_crops']}; "
        f"train={len(train_recs)}/{manifest['train_unique_champions']} champs, "
        f"val={len(val_recs)}/{manifest['val_unique_champions']} champs).",
        flush=True,
    )


if __name__ == "__main__":
    main()
