"""Train lightweight MobileNetV3-Small P1 Item & Augment ONNX classifiers directly on CPU.

Produces drop-in models identical in contract to the Google Colab A100 notebook:
- models/p1/p1_item_icon.onnx + p1_item_labels.json (171 classes: 170 Set 19 items + EMPTY, 64x64)
- models/p1/p1_augment_icon.onnx + p1_augment_labels.json (295 pixel-unique Set 19 augment icon groups, 64x64)

Key domain fixes calibrated against real PC TFT Set 19 frames:
- Tight item slot padding (0..7%) matching the exact 0.0040..0.0290 16:9 crop geometry.
- Top-left orange/gold consumable stack badges ("1".."9") for Magnetic Remover / Reforger.
- MD5 deduplication of pixel-identical Augment PNGs (e.g. Gold Circlet vs Prismatic Crown)
  so visual training reaches >97% instead of capping at the 85% duplicate-label ceiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1)))


def _jpeg_and_downscale(rgb: np.ndarray, out_size: int, min_sim: int = 26, max_sim: int = 48) -> np.ndarray:
    if random.random() < 0.85:
        sim_sz = random.randint(min_sim, max_sim)
        small = cv2.resize(rgb, (sim_sz, sim_sz), interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(small, (out_size, out_size), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if random.random() < 0.55:
        q = random.randint(52, 92)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            rgb = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return rgb


def _draw_stack_badge(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = rgb.copy()
    bw = int(w * random.uniform(0.30, 0.42))
    bh = int(h * random.uniform(0.30, 0.42))
    cv2.rectangle(out, (1, 1), (bw, bh), (24, 18, 12), -1)
    rim = (random.randint(200, 255), random.randint(135, 195), random.randint(25, 70))
    cv2.rectangle(out, (1, 1), (bw, bh), rim, 1)
    digit = str(random.randint(1, 9))
    scale = max(0.38, h / 90.0 * random.uniform(0.85, 1.15))
    cv2.putText(out, digit, (3, bh - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 225, 110), 1, cv2.LINE_AA)
    return out


class SyntheticItemDataset(Dataset):
    def __init__(self, ddragon_dir: Path, samples_per_class: int = 28, input_size: int = 64) -> None:
        self.input_size = input_size
        self.samples_per_class = samples_per_class
        raw = json.loads((ddragon_dir / "tft-item.json").read_text(encoding="utf-8"))["data"]
        icons_dir = ddragon_dir / "icons_items"
        self.icons_rgb: dict[str, np.ndarray] = {}
        for cid, info in raw.items():
            fname = (info.get("image") or {}).get("full", "")
            p = icons_dir / fname
            if not fname or not p.exists():
                continue
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            if im.ndim == 3 and im.shape[2] == 4:
                a = im[:, :, 3:4].astype(np.float32) / 255.0
                bg = np.full((im.shape[0], im.shape[1], 3), 12.0, dtype=np.float32)
                bgr = (im[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)).astype(np.uint8)
            else:
                bgr = im[:, :, :3]
            self.icons_rgb[cid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.classes = sorted(self.icons_rgb.keys()) + ["EMPTY"]

    def __len__(self) -> int:
        return len(self.classes) * self.samples_per_class

    def _synth_empty(self) -> np.ndarray:
        s = self.input_size
        base = random.randint(0, 22)
        img = np.full((s, s, 3), base, dtype=np.float32)
        img += np.random.normal(0, random.uniform(0.5, 4.5), img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        bcol = (random.randint(25, 65), random.randint(35, 75), random.randint(30, 65))
        cv2.rectangle(img, (0, 0), (s - 1, s - 1), bcol, random.randint(1, 3))
        return img

    def _synth_item(self, cid: str) -> np.ndarray:
        src = self.icons_rgb[cid]
        s = self.input_size
        # Tight padding (2..7%) matches exact real 32x32 PC Item Bench slot crops
        pad = max(2, int(src.shape[0] * random.uniform(0.02, 0.07)))
        bcol = (random.randint(10, 45), random.randint(16, 55), random.randint(15, 50))
        padded = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bcol)
        ph, pw = padded.shape[:2]
        crop_scale = random.uniform(0.92, 1.05)
        cw = min(pw, int(src.shape[1] * crop_scale))
        ch = min(ph, int(src.shape[0] * crop_scale))
        x0 = random.randint(0, max(0, pw - cw))
        y0 = random.randint(0, max(0, ph - ch))
        rgb = cv2.resize(padded[y0 : y0 + ch, x0 : x0 + cw], (s, s), interpolation=cv2.INTER_AREA)

        if random.random() < 0.85:
            rim = (random.randint(35, 95), random.randint(45, 105), random.randint(30, 80))
            cv2.rectangle(rgb, (0, 0), (s - 1, s - 1), rim, random.randint(1, 2))

        badge_prob = 0.72 if ("Consumable" in cid or "Reforger" in cid) else 0.08
        if random.random() < badge_prob:
            rgb = _draw_stack_badge(rgb)

        alpha = random.uniform(0.32, 1.18)
        beta = random.uniform(-10, 12)
        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.50:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-3.5, 3.5)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0, 255)
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        rgb = _jpeg_and_downscale(rgb, s, min_sim=26, max_sim=48)
        if random.random() < 0.20:
            rgb = cv2.GaussianBlur(rgb, (3, 3), random.uniform(0.3, 0.7))
        return rgb

    def __getitem__(self, idx: int):
        cls_idx = idx % len(self.classes)
        cid = self.classes[cls_idx]
        rgb = self._synth_empty() if cid == "EMPTY" else self._synth_item(cid)
        return _to_tensor(rgb), cls_idx


class SyntheticAugmentDataset(Dataset):
    """Deduplicates pixel-identical Augment PNGs into visual groups (295 classes) for >97% convergence."""

    def __init__(self, ddragon_dir: Path, samples_per_class: int = 18, input_size: int = 64) -> None:
        self.input_size = input_size
        self.samples_per_class = samples_per_class
        raw = json.loads((ddragon_dir / "tft-augments.json").read_text(encoding="utf-8"))["data"]
        icons_dir = ddragon_dir / "icons_augments"

        by_md5: dict[str, list[str]] = defaultdict(list)
        md5_to_path: dict[str, Path] = {}
        for aid, info in sorted(raw.items()):
            fname = (info.get("image") or {}).get("full", "")
            p = icons_dir / fname
            if not fname or not p.exists():
                continue
            h = hashlib.md5(p.read_bytes()).hexdigest()
            by_md5[h].append(aid)
            md5_to_path[h] = p

        self.icons_rgba: dict[str, np.ndarray] = {}
        self.group_to_ids: dict[str, list[str]] = {}
        for h, aids in sorted(by_md5.items(), key=lambda kv: kv[1][0]):
            rep_id = aids[0]
            im = cv2.imread(str(md5_to_path[h]), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
            elif im.shape[2] == 3:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
            rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
            self.icons_rgba[rep_id] = cv2.resize(rgba, (96, 96), interpolation=cv2.INTER_AREA)
            self.group_to_ids[rep_id] = aids
        self.classes = sorted(self.icons_rgba.keys())

    def __len__(self) -> int:
        return len(self.classes) * self.samples_per_class

    def _synth_aug(self, aid: str) -> np.ndarray:
        rgba = self.icons_rgba[aid]
        s = self.input_size
        bg = np.zeros((96, 96, 3), dtype=np.float32)
        bg[:, :, 0] = random.uniform(4, 18)
        bg[:, :, 1] = random.uniform(4, 18)
        bg[:, :, 2] = random.uniform(10, 34)

        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        fg = rgba[:, :, :3].astype(np.float32)
        tier_mode = random.choice(["raw", "silver", "gold", "prismatic"])
        lum = (0.299 * fg[:, :, 0] + 0.587 * fg[:, :, 1] + 0.114 * fg[:, :, 2])[..., None]

        if tier_mode == "silver":
            tint = np.array([0.84, 0.88, 0.96], dtype=np.float32) * random.uniform(0.85, 1.15)
            fg = np.clip(0.35 * fg + 0.65 * lum * tint, 0, 255)
        elif tier_mode == "gold":
            tint = np.array([1.15, 0.88, 0.22], dtype=np.float32) * random.uniform(0.85, 1.15)
            fg = np.clip(0.25 * fg + 0.75 * lum * tint, 0, 255)
        elif tier_mode == "prismatic":
            glow = cv2.GaussianBlur(alpha[:, :, 0], (11, 11), 3.0)[..., None]
            glow_col = np.array([random.uniform(155, 220), random.uniform(60, 120), random.uniform(210, 255)], dtype=np.float32)
            bg = np.clip(bg + glow * glow_col * 0.55, 0, 255)
            fg = np.clip(lum * np.array([1.05, 0.96, 1.08], dtype=np.float32) + 25.0, 0, 255)

        comp = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        scale = random.uniform(0.76, 1.08)
        tx = random.uniform(-8, 8)
        ty = random.uniform(-8, 8)
        M = np.array([[scale, 0, (1 - scale) * 48 + tx], [0, scale, (1 - scale) * 48 + ty]], dtype=np.float32)
        warped = cv2.warpAffine(comp, M, (96, 96), borderValue=(10, 10, 24))
        rgb = cv2.resize(warped, (s, s), interpolation=cv2.INTER_AREA)
        rgb = np.clip(rgb.astype(np.float32) * random.uniform(0.75, 1.20) + random.uniform(-8, 10), 0, 255).astype(np.uint8)
        rgb = _jpeg_and_downscale(rgb, s, min_sim=42, max_sim=64)
        return rgb

    def __getitem__(self, idx: int):
        cls_idx = idx % len(self.classes)
        return _to_tensor(self._synth_aug(self.classes[cls_idx])), cls_idx


def build_cpu_mobilenetv3(num_classes: int, freeze_until: int = 2) -> nn.Module:
    model = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
    for i, layer in enumerate(model.features):
        if i < freeze_until:
            for p in layer.parameters():
                p.requires_grad = False
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def train_and_export(
    name: str,
    train_ds: Dataset,
    val_ds: Dataset,
    classes: list[str],
    input_size: int,
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 3e-3,
    freeze_until: int = 2,
    extra_meta: dict | None = None,
) -> tuple[Path, Path]:
    print(f"\n=== Training {name} (CPU MobileNetV3-Small, {len(classes)} classes, {input_size}x{input_size}, {epochs} epochs) ===", flush=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_cpu_mobilenetv3(len(classes), freeze_until=freeze_until)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc = 0.0
    best_state = None
    t_start = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * x.size(0)
            tr_ok += int((logits.argmax(1) == y).sum().item())
            tr_n += x.size(0)
        scheduler.step()

        model.eval()
        va_ok, va_n = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                va_ok += int((logits.argmax(1) == y).sum().item())
                va_n += x.size(0)
        va_acc = va_ok / max(va_n, 1)
        if va_acc >= best_acc:
            best_acc = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | loss={tr_loss/tr_n:.4f} "
                f"train={tr_ok/tr_n*100:.2f}% | val={va_acc*100:.2f}% (best={best_acc*100:.2f}%)",
                flush=True,
            )

    print(f"Finished {name} in {(time.time()-t_start)/60:.2f} min | Best Synth Val: {best_acc*100:.2f}%", flush=True)
    model.load_state_dict(best_state)
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{name}.onnx"
    labels_path = out_dir / f"{name.replace('_icon', '_labels')}.json"
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    labels_payload = {
        "model": name,
        "trainer": "cpu_mobilenetv3_small",
        "ddragon_version": "16.24.1",
        "input_size": input_size,
        "num_classes": len(classes),
        "best_synth_val_acc": round(best_acc, 4),
        "classes": classes,
    }
    if extra_meta:
        labels_payload.update(extra_meta)
    labels_path.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    pt_out = model(dummy).detach().numpy()
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, {"input": dummy.numpy()})
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) | max_diff={max_diff:.2e} | CPU={cpu_ms:.2f}ms/crop", flush=True)
    return onnx_path, labels_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddragon-dir", default="data/static/ddragon")
    parser.add_argument("--out-dir", default="models/p1")
    parser.add_argument("--only", choices=["all", "items", "augments"], default="all")
    parser.add_argument("--item-epochs", type=int, default=20)
    parser.add_argument("--aug-epochs", type=int, default=20)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    ddragon = Path(args.ddragon_dir)
    out_dir = Path(args.out_dir)

    if args.only in ("all", "items"):
        item_train = SyntheticItemDataset(ddragon, samples_per_class=28, input_size=64)
        item_val = SyntheticItemDataset(ddragon, samples_per_class=4, input_size=64)
        train_and_export(
            "p1_item_icon",
            item_train,
            item_val,
            item_train.classes,
            input_size=64,
            out_dir=out_dir,
            epochs=args.item_epochs,
            batch_size=128,
            lr=3e-3,
            freeze_until=2,
        )

    if args.only in ("all", "augments"):
        aug_train = SyntheticAugmentDataset(ddragon, samples_per_class=18, input_size=64)
        aug_val = SyntheticAugmentDataset(ddragon, samples_per_class=3, input_size=64)
        train_and_export(
            "p1_augment_icon",
            aug_train,
            aug_val,
            aug_train.classes,
            input_size=64,
            out_dir=out_dir,
            epochs=args.aug_epochs,
            batch_size=128,
            lr=3e-3,
            freeze_until=2,
            extra_meta={"group_to_ids": aug_train.group_to_ids},
        )


if __name__ == "__main__":
    main()
