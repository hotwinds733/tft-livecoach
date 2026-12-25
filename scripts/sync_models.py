"""One-click sync script for Windows 11 / Mac / Linux: fetches trained ONNX weights & Data Dragon icons."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from tft_livecoach.core.catalog import TFTCatalog

MODELS_BUNDLE_URL = (
    "https://raw.githubusercontent.com/hotwinds733/tft-livecoach/datasets/tft_active_onnx_models_v2.zip"
)
REQUIRED_FILES = [
    Path("models/p1/p1_item_icon.onnx"),
    Path("models/p1/p1_item_labels.json"),
    Path("models/p1/p1_augment_icon.onnx"),
    Path("models/p1/p1_augment_labels.json"),
    Path("models/p2/p2_unit_3d.onnx"),
    Path("models/p2/p2_unit_3d_labels.json"),
]


def sync_all(force: bool = False) -> None:
    missing = [p for p in REQUIRED_FILES if force or not p.exists()]
    if missing:
        print(f"Downloading verified ONNX model bundle from {MODELS_BUNDLE_URL} ...", flush=True)
        tmp_zip = Path("data/exports/tft_active_onnx_models_v2.zip")
        tmp_zip.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(MODELS_BUNDLE_URL, headers={"User-Agent": "TFT-LiveCoach/0.5"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            tmp_zip.write_bytes(resp.read())
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(models_dir)
        print(f"Unpacked trained P1 & P2 ONNX weights to {models_dir.resolve()}", flush=True)
    else:
        print("All P1 & P2 ONNX model weights are already present.", flush=True)

    cat = TFTCatalog(Path("data/static/ddragon"))
    icons_dir = Path("data/static/ddragon/icons")
    if not icons_dir.exists() or len(list(icons_dir.glob("*.png"))) < 20:
        print("Downloading official Riot Data Dragon champion icons for shop visual backup...", flush=True)
        n = cat.download_champion_icons()
        print(f"Downloaded {n} champion icons.", flush=True)
    else:
        print("Data Dragon champion icons already cached.", flush=True)


if __name__ == "__main__":
    sync_all()
