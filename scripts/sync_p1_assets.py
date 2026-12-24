"""Sync official Riot Data Dragon zh_CN Set 19 P1 icons (items, augments, traits)."""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


DDRAGON_DIR = Path("data/static/ddragon")
HEADERS = {"User-Agent": "TFT-LiveCoach/0.2"}

GROUPS = [
    ("tft-item.json", "tft-item", "icons_items"),
    ("tft-augments.json", "tft-augment", "icons_augments"),
    ("tft-trait.json", "tft-trait", "icons_traits"),
]


def _download_one(url: str, dst: Path) -> tuple[str, bool, str]:
    if dst.exists() and dst.stat().st_size > 100:
        return (dst.name, True, "cached")
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) < 100:
            return (dst.name, False, f"too_small:{len(data)}")
        dst.write_bytes(data)
        return (dst.name, True, "downloaded")
    except Exception as exc:
        return (dst.name, False, str(exc))


def main() -> None:
    manifest: dict[str, object] = {"groups": {}}
    for json_name, cdn_group, out_subdir in GROUPS:
        fp = DDRAGON_DIR / json_name
        raw = json.loads(fp.read_text(encoding="utf-8"))
        version = raw.get("version", "16.24.1")
        out_dir = DDRAGON_DIR / out_subdir
        out_dir.mkdir(parents=True, exist_ok=True)

        tasks: list[tuple[str, Path]] = []
        seen_files: set[str] = set()
        for entry_id, info in raw.get("data", {}).items():
            img_info = info.get("image") or {}
            fname = img_info.get("full", "")
            group = img_info.get("group", cdn_group)
            if not fname or fname in seen_files:
                continue
            seen_files.add(fname)
            url = f"https://ddragon.leagueoflegends.com/cdn/{version}/img/{group}/{fname}"
            tasks.append((url, out_dir / fname))

        ok = 0
        downloaded = 0
        failed: list[tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_download_one, url, dst) for url, dst in tasks]
            for fut in as_completed(futs):
                name, success, status = fut.result()
                if success:
                    ok += 1
                    if status == "downloaded":
                        downloaded += 1
                else:
                    failed.append((name, status))

        manifest["groups"][cdn_group] = {
            "version": version,
            "unique_icons": len(tasks),
            "available": ok,
            "newly_downloaded": downloaded,
            "failed_count": len(failed),
            "failed_sample": failed[:10],
        }
        print(
            f"[{cdn_group}] version={version} unique={len(tasks)} ok={ok} "
            f"new={downloaded} failed={len(failed)}"
        )

    (DDRAGON_DIR / "p1_icons_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
