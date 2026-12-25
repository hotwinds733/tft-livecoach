#!/usr/bin/env python3
"""Compliant multi-region Riot TFT API collector for Set 19 Patch V19.2 Ranked Challenger/GM matches.

Strictly adheres to Riot API policies & CN patch parity:
- Reads API key strictly from environment variable (`RIOT_TFT_API_KEY` or `RIOT_API_KEY`).
- Respects per-region Riot Personal/Dev rate limits (token bucket + automatic HTTP 429 Retry-After backoff).
- Filters strictly to:
    * `tft_set_number == 19` (Set 19 Prismatic Tour / 棱彩音乐盛典)
    * `queue_id == 1100` (Standard Ranked TFT only — no normals/hyper-roll/double-up)
    * `game_datetime >= min_timestamp_ms` (default 2026-12-18 00:00 UTC, strictly inside Patch 19.2 matching CN V19.2)
- Runs independent worker threads per routing region (`asia` for KR, `sea` for TW2, `americas` for NA1)
  since Riot enforces application rate limits per region.
- Writes deduplicated compact match records to JSONL (resumable across restarts).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Optional

REGION_CONFIGS: dict[str, tuple[str, str]] = {
    "kr": ("kr", "asia"),
    "tw2": ("tw2", "sea"),
    "na1": ("na1", "americas"),
    "euw1": ("euw1", "europe"),
}


class RegionRateLimiter:
    """Thread-safe dual-window token bucket honoring Riot 20/1s and 100/120s limits with safety margin."""

    def __init__(self, per_sec: int = 16, per_2min: int = 92) -> None:
        self.per_sec = per_sec
        self.per_2min = per_2min
        self._lock = threading.Lock()
        self._sec_ts: deque[float] = deque()
        self._min_ts: deque[float] = deque()
        self._cooldown_until: float = 0.0

    def notify_429(self, retry_after_sec: float) -> None:
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + max(1.0, retry_after_sec))

    def acquire(self) -> None:
        while True:
            wait = 0.0
            with self._lock:
                now = time.monotonic()
                if now < self._cooldown_until:
                    wait = self._cooldown_until - now
                else:
                    while self._sec_ts and now - self._sec_ts[0] >= 1.05:
                        self._sec_ts.popleft()
                    while self._min_ts and now - self._min_ts[0] >= 121.0:
                        self._min_ts.popleft()

                    if len(self._sec_ts) >= self.per_sec:
                        wait = max(wait, 1.05 - (now - self._sec_ts[0]))
                    if len(self._min_ts) >= self.per_2min:
                        wait = max(wait, 121.0 - (now - self._min_ts[0]))

                    if wait <= 0.0:
                        self._sec_ts.append(now)
                        self._min_ts.append(now)
                        return
            time.sleep(min(wait, 5.0))


def riot_get(url: str, api_key: str, limiter: RegionRateLimiter, max_retries: int = 4) -> Optional[Any]:
    for attempt in range(max_retries):
        limiter.acquire()
        req = urllib.request.Request(
            url,
            headers={
                "X-Riot-Token": api_key,
                "User-Agent": "TFT-LiveCoach-Research/1.0",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                ra = float(exc.headers.get("Retry-After", "5") or "5")
                limiter.notify_429(ra + 0.5)
                continue
            if exc.code in (500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            if exc.code == 404:
                return None
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1.5 * (attempt + 1))
    return None


def compact_match(raw: dict[str, Any], platform: str, region: str) -> dict[str, Any]:
    meta = raw.get("metadata", {})
    info = raw.get("info", {})
    participants = []
    for p in info.get("participants", []):
        units = [
            {
                "character_id": u.get("character_id", ""),
                "tier": int(u.get("tier", 1)),
                "rarity": int(u.get("rarity", 0)),
                "itemNames": list(u.get("itemNames") or []),
            }
            for u in p.get("units", [])
        ]
        traits = [
            {
                "name": t.get("name", ""),
                "num_units": int(t.get("num_units", 0)),
                "tier_current": int(t.get("tier_current", 0)),
                "style": int(t.get("style", 0)),
            }
            for t in p.get("traits", [])
            if int(t.get("tier_current", 0)) > 0
        ]
        participants.append(
            {
                "placement": int(p.get("placement", 8)),
                "level": int(p.get("level", 1)),
                "last_round": int(p.get("last_round", 0)),
                "gold_left": int(p.get("gold_left", 0)),
                "total_damage_to_players": int(p.get("total_damage_to_players", 0)),
                "units": units,
                "traits": traits,
            }
        )
    return {
        "match_id": meta.get("match_id", ""),
        "platform": platform,
        "region": region,
        "game_datetime": int(info.get("game_datetime", 0)),
        "game_length": float(info.get("game_length", 0.0)),
        "game_version": info.get("game_version", ""),
        "tft_set_number": int(info.get("tft_set_number", 0)),
        "queue_id": int(info.get("queue_id", 0)),
        "participants": participants,
    }


def collect_region(
    platform: str,
    region: str,
    api_key: str,
    target_matches: int,
    min_ts_ms: int,
    seen_ids: set[str],
    out_file: Path,
    write_lock: threading.Lock,
    stats: dict[str, int],
) -> None:
    limiter = RegionRateLimiter(per_sec=15, per_2min=92)
    puuids: list[str] = []

    for tier in ("challenger", "grandmaster", "master"):
        data = riot_get(f"https://{platform}.api.riotgames.com/tft/league/v1/{tier}", api_key, limiter)
        if not data:
            continue
        entries = sorted(data.get("entries", []), key=lambda x: x.get("leaguePoints", 0), reverse=True)
        for e in entries:
            p = e.get("puuid")
            if p and p not in puuids:
                puuids.append(p)
        if len(puuids) >= 350:
            break

    print(f"[{platform.upper()}] Loaded {len(puuids)} Challenger/GM/Master PUUIDs", flush=True)

    # Gather unique match IDs first (in small batches of players so we don't burn requests unnecessarily)
    candidate_mids: deque[str] = deque()
    seen_candidates: set[str] = set()
    p_idx = 0
    collected_here = 0
    skipped_old_or_nonranked = 0
    start_ts = int(min_ts_ms // 1000)

    while collected_here < target_matches:
        # Refill candidate match IDs from next batch of players
        while len(candidate_mids) < 30 and p_idx < len(puuids):
            puuid = puuids[p_idx]
            p_idx += 1
            mids = riot_get(
                f"https://{region}.api.riotgames.com/tft/match/v1/matches/by-puuid/{puuid}/ids?startTime={start_ts}&count=20",
                api_key,
                limiter,
            )
            if not mids:
                continue
            for mid in mids:
                if mid not in seen_ids and mid not in seen_candidates:
                    seen_candidates.add(mid)
                    candidate_mids.append(mid)

        if not candidate_mids:
            print(f"[{platform.upper()}] Exhausted candidates after {collected_here} matches.", flush=True)
            break

        mid = candidate_mids.popleft()
        raw = riot_get(f"https://{region}.api.riotgames.com/tft/match/v1/matches/{mid}", api_key, limiter)
        if not raw or "info" not in raw:
            continue

        info = raw["info"]
        set_num = int(info.get("tft_set_number", 0))
        qid = int(info.get("queue_id", 0))
        gdt = int(info.get("game_datetime", 0))
        if set_num != 19 or qid != 1100 or gdt < min_ts_ms:
            skipped_old_or_nonranked += 1
            continue

        rec = compact_match(raw, platform=platform, region=region)
        if len(rec["participants"]) != 8:
            continue

        with write_lock:
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            with out_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats[platform] = stats.get(platform, 0) + 1
            collected_here += 1
            if collected_here % 25 == 0 or collected_here == target_matches:
                dt_str = datetime.datetime.fromtimestamp(gdt / 1000, tz=datetime.timezone.utc).strftime("%m-%d %H:%M")
                print(
                    f"[{platform.upper()}] {collected_here}/{target_matches} ranked S19 V19.2 matches "
                    f"(skipped={skipped_old_or_nonranked}, sample_dt={dt_str} UTC)",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Set 19 V19.2 Challenger/GM ranked TFT matches via Riot API")
    parser.add_argument("--regions", default="kr,tw2,na1,euw1", help="Comma-separated platforms (kr,tw2,na1,euw1)")
    parser.add_argument("--per-region", type=int, default=220, help="Target ranked matches per region")
    parser.add_argument(
        "--since",
        default="2026-12-18T00:00:00Z",
        help="UTC ISO cutoff (strictly inside Patch V19.2 matching CN 12/16 release)",
    )
    parser.add_argument("--out", default="data/meta_s19/matches_v19_2.jsonl", help="Output JSONL path")
    args = parser.parse_args()

    api_key = (os.environ.get("RIOT_TFT_API_KEY") or os.environ.get("RIOT_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("ERROR: Set RIOT_TFT_API_KEY (or RIOT_API_KEY) environment variable first.")

    min_dt = datetime.datetime.fromisoformat(args.since.replace("Z", "+00:00"))
    min_ts_ms = int(min_dt.timestamp() * 1000)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                seen_ids.add(json.loads(line)["match_id"])
            except Exception:
                pass
    print(f"Resuming with {len(seen_ids)} existing matches in {out_path} (cutoff >= {args.since})", flush=True)

    write_lock = threading.Lock()
    stats: dict[str, int] = {}
    threads: list[threading.Thread] = []
    t0 = time.time()

    for plat_name in [p.strip().lower() for p in args.regions.split(",") if p.strip()]:
        if plat_name not in REGION_CONFIGS:
            continue
        plat, reg = REGION_CONFIGS[plat_name]
        th = threading.Thread(
            target=collect_region,
            args=(plat, reg, api_key, args.per_region, min_ts_ms, seen_ids, out_path, write_lock, stats),
            name=f"riot-{plat}",
            daemon=True,
        )
        th.start()
        threads.append(th)

    for th in threads:
        th.join()

    elapsed = time.time() - t0
    print(
        f"Done in {elapsed:.1f}s | newly collected: {sum(stats.values())} ({stats}) | total unique matches: {len(seen_ids)} (~{len(seen_ids)*8} boards)",
        flush=True,
    )


if __name__ == "__main__":
    main()
