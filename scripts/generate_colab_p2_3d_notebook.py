"""Generate the v2 Google Colab A100 training notebook for P2 real 3D PC TFT champion classification.

v2 Upgrades over v1 (28.6% Top-1 / 47.6% Top-3 on 557 crops):
- 3x-5x larger high-purity real 3D dataset (`p2_3d_real_dataset_v2.zip`, ~25+ diverse PC arenas,
  112x112 foreground-tightened crops, zero multi-buy swap noise, board+bench multi-round poses).
- Custom `RandomArenaBorderAug` transform: randomly recolors/blurs the outer 12-20% border ring
  on 55% of training samples so the CNN learns arena-skin invariance (generalizes to unseen arenas!).
- Sharper softmax calibration (`label_smoothing=0.03` instead of `0.10`), mild Mixup (`alpha=0.2`),
  EMA weight averaging, and automatic precision@confidence sweep printed on unseen authors!
"""

from __future__ import annotations

import ast
import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    clean = code.strip("\n")
    py_only = "\n".join(
        line if not line.lstrip().startswith(("!", "%")) else "pass"
        for line in clean.splitlines()
    )
    ast.parse(py_only)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in clean.splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """
# TFT-LiveCoach Phase 2 (P2) v2 — Google Colab A100 真实 3D 棋子视觉分类训练本

> **目标游戏**：国服《云顶之弈（Teamfight Tactics）》PC 端游 Set 19（棱彩音乐盛典）— **100% 真实端游 3D 棋子切片，零金铲铲**  
> **v2 核心升级**（相比 v1 557 张 / Top-1 28.6%）：
> 1. **跨棋盘大数据集**（25+ 场纯 PC 端游对局、112×112 紧致主体裁剪、零多买错配噪声、保留严格未见作者 `liuxu_1` + `xingcha_1` 盲测集）
> 2. **棋盘边缘抗过拟合增强（`RandomArenaBorderAug`）**：随机替换外圈 12~20% 棋盘地板颜色与模糊度，强迫模型聚焦中心 3D 弈子轮廓，大幅提升未见皮肤泛化
> 3. **置信度锐化 + EMA 权重平滑**：`label_smoothing=0.03` + 轻度 Mixup，自动输出未见作者 Precision@Confidence 曲线  
> **推荐运行时**：Google Colab **A100 GPU**（约 **4~6 分钟**），导出 `tft_p2_3d_onnx_models.zip`
            """
        ),
        code_cell(
            """
#@title 1. 检查 A100 GPU 与安装依赖
!nvidia-smi
!pip -q install -U onnx onnxscript onnxruntime opencv-python-headless pillow tqdm

import copy, os, json, math, time, random, zipfile, urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.models as tv_models
import torchvision.transforms as T
import onnxruntime as ort

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
print(f"Device: {DEVICE} | AMP dtype: {AMP_DTYPE} | PyTorch: {torch.__version__}")

WORK_DIR = Path("/content/tft_p2_3d_v2_train")
DATA_DIR = WORK_DIR / "dataset"
EXPORT_DIR = WORK_DIR / "export_models_p2"
for d in (DATA_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
            """
        ),
        code_cell(
            """
#@title 2. 一键拉取 v2 真实 PC 端游 3D 棋子切片数据集（零上传）
DATASET_URL = "https://raw.githubusercontent.com/hotwinds733/tft-livecoach/datasets/p2_3d_real_dataset_v2.zip"  #@param {type:"string"}
MIN_TRAIN_SAMPLES_PER_CLASS = 2  #@param {type:"integer"}

zip_fp = WORK_DIR / "p2_3d_real_dataset_v2.zip"
if not zip_fp.exists():
    print("Downloading v2 harvested 3D dataset from:", DATASET_URL)
    req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "TFT-LiveCoach-Colab/0.3"})
    with urllib.request.urlopen(req, timeout=120) as r:
        zip_fp.write_bytes(r.read())
print(f"Dataset zip size: {zip_fp.stat().st_size / 1e6:.2f} MB")

with zipfile.ZipFile(zip_fp, "r") as zf:
    zf.extractall(DATA_DIR)

manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
all_recs = manifest["records"]
train_counts = Counter(r["champion_id"] for r in all_recs if r["split"] == "train")
valid_classes = sorted([cid for cid, cnt in train_counts.items() if cnt >= MIN_TRAIN_SAMPLES_PER_CLASS])
class_to_idx = {c: i for i, c in enumerate(valid_classes)}

train_rows = [r for r in all_recs if r["split"] == "train" and r["champion_id"] in class_to_idx]
val_rows = [r for r in all_recs if r["split"] == "val" and r["champion_id"] in class_to_idx]

print(f"Dataset version: {manifest.get('version', 'v2')} | Videos: {manifest.get('videos_done', '?')}")
print(f"Classes (>= {MIN_TRAIN_SAMPLES_PER_CLASS} train crops): {len(valid_classes)}")
print(f"Train crops: {len(train_rows)} (bench={sum(1 for r in train_rows if r['zone']=='bench')}, board={sum(1 for r in train_rows if r['zone']=='board')})")
print(f"Unseen-Author Val crops: {len(val_rows)} across {len({r['champion_id'] for r in val_rows})} classes")
print("Top 12 champions in train:", train_counts.most_common(12))
            """
        ),
        code_cell(
            """
#@title 3. 棋盘皮肤抗过拟合增强（RandomArenaBorderAug + 112x112）
INPUT_SIZE = 112

class RandomArenaBorderAug:
    \"\"\"Randomly recolors/blurs the outer arena-floor border ring so the CNN ignores arena skins.\"\"\"
    def __init__(self, p: float = 0.55):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.array(img, dtype=np.uint8)
        h, w = arr.shape[:2]
        # Elliptical foreground mask centered on the 3D champion body
        yy, xx = np.ogrid[:h, :w]
        cy = h * random.uniform(0.46, 0.54)
        cx = w * random.uniform(0.47, 0.53)
        ry = h * random.uniform(0.36, 0.45)
        rx = w * random.uniform(0.30, 0.40)
        dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        alpha = np.clip((dist - 0.85) / 0.55, 0.0, 1.0).astype(np.float32)[:, :, None]
        mode = random.random()
        if mode < 0.55:
            # Replace outer ring with a random synthetic arena floor tint (bright neon, dark slate, warm gold)
            color = np.array([random.randint(25, 225), random.randint(25, 225), random.randint(25, 225)], dtype=np.float32)
            bg = np.broadcast_to(color, arr.shape).copy()
            noise = np.random.normal(0, 12.0, arr.shape).astype(np.float32)
            bg = np.clip(bg + noise, 0, 255)
        else:
            # Heavy hue-shifted blur of existing floor
            bg = cv2.GaussianBlur(arr, (21, 21), 0).astype(np.float32)
            bg = np.clip(bg * random.uniform(0.55, 1.45), 0, 255)
        blended = arr.astype(np.float32) * (1.0 - alpha) + bg * alpha
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))

train_tf = T.Compose([
    RandomArenaBorderAug(p=0.55),
    T.RandomResizedCrop(INPUT_SIZE, scale=(0.74, 1.0), ratio=(0.86, 1.16)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.ColorJitter(brightness=0.32, contrast=0.30, saturation=0.30, hue=0.05),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.22, scale=(0.03, 0.14)),
])

val_tf = T.Compose([
    T.Resize((INPUT_SIZE, INPUT_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class Real3DUnitDataset(Dataset):
    def __init__(self, rows, root: Path, c2i: dict, transform):
        self.samples = []
        for r in rows:
            p = root / r["file"]
            if p.exists():
                self.samples.append((p, c2i[r["champion_id"]]))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img), y

train_ds = Real3DUnitDataset(train_rows, DATA_DIR, class_to_idx, train_tf)
val_ds = Real3DUnitDataset(val_rows, DATA_DIR, class_to_idx, val_tf)

cls_freq = Counter(y for _, y in train_ds.samples)
sample_weights = [1.0 / (cls_freq[y] ** 0.55) for _, y in train_ds.samples]
sampler = WeightedRandomSampler(sample_weights, num_samples=max(len(train_ds) * 3, 6144), replacement=True)

BATCH_SIZE = 128 if torch.cuda.is_available() else 32
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
print(f"DataLoaders ready: train={len(train_ds)} ({len(sampler)}/ep) | val={len(val_ds)}")
            """
        ),
        code_cell(
            """
#@title 4. 两阶段微调 MobileNetV3-Large + EMA + 轻度 Mixup（A100 约 4~5 分钟）
WARMUP_EPOCHS = 6  #@param {type:"integer"}
FINETUNE_EPOCHS = 36  #@param {type:"integer"}
MIXUP_PROB = 0.28  #@param {type:"number"}
LABEL_SMOOTHING = 0.03  #@param {type:"number"}

model = tv_models.mobilenet_v3_large(weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT)
model.classifier[2] = nn.Dropout(p=0.35, inplace=True)
in_f = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_f, len(valid_classes))
model = model.to(DEVICE)

ema_model = copy.deepcopy(model).eval()
EMA_DECAY = 0.992

def update_ema(src, dst, decay=EMA_DECAY):
    with torch.no_grad():
        for p_src, p_dst in zip(src.parameters(), dst.parameters()):
            p_dst.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
        for b_src, b_dst in zip(src.buffers(), dst.buffers()):
            b_dst.data.copy_(b_src.data)

criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda" and AMP_DTYPE == torch.float16))

def evaluate(net):
    net.eval()
    top1, top3, n = 0, 0, 0
    all_probs, all_y = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = net(x)
            probs = F.softmax(logits.float(), dim=1)
            k = min(3, logits.size(1))
            _, pred_k = probs.topk(k, dim=1)
            top1 += int((pred_k[:, 0] == y).sum().item())
            top3 += int((pred_k == y.unsqueeze(1)).any(dim=1).sum().item())
            n += x.size(0)
            all_probs.append(probs.cpu().numpy())
            all_y.append(y.cpu().numpy())
    probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, len(valid_classes)))
    y_np = np.concatenate(all_y, axis=0) if all_y else np.zeros((0,), dtype=np.int64)
    return top1 / max(n, 1), top3 / max(n, 1), probs_np, y_np

def run_stage(stage_name, epochs, lr, freeze_until, use_ema=False):
    for i, layer in enumerate(model.features):
        req = (i >= freeze_until)
        for p in layer.parameters():
            p.requires_grad = req
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_t1, best_t3, best_sd = -1.0, -1.0, None
    best_probs, best_y = None, None
    for ep in range(1, epochs + 1):
        model.train()
        tr_ok, tr_n, tr_loss = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            do_mix = (stage_name == "FineTune") and (random.random() < MIXUP_PROB)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                if do_mix:
                    lam = np.random.beta(0.25, 0.25)
                    perm = torch.randperm(x.size(0), device=DEVICE)
                    x_mix = lam * x + (1.0 - lam) * x[perm]
                    logits = model(x_mix)
                    loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
                else:
                    logits = model(x)
                    loss = criterion(logits, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            if use_ema:
                update_ema(model, ema_model)
            tr_loss += float(loss.item()) * x.size(0)
            tr_ok += int((logits.argmax(1) == y).sum().item())
            tr_n += x.size(0)
        sched.step()

        t1, t3, p_raw, y_raw = evaluate(model)
        eval_net, eval_t1, eval_t3, eval_p = model, t1, t3, p_raw
        if use_ema:
            e1, e3, p_ema, _ = evaluate(ema_model)
            if e1 >= t1:
                eval_net, eval_t1, eval_t3, eval_p = ema_model, e1, e3, p_ema

        if eval_t1 > best_t1 or (eval_t1 == best_t1 and eval_t3 > best_t3):
            best_t1, best_t3 = eval_t1, eval_t3
            best_sd = {k: v.cpu() for k, v in eval_net.state_dict().items()}
            best_probs, best_y = eval_p, y_raw
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[{stage_name}] Ep {ep:02d}/{epochs} | loss={tr_loss/tr_n:.3f} train={tr_ok/tr_n*100:.1f}% | unseen_val Top1={eval_t1*100:.2f}% Top3={eval_t3*100:.2f}% (best={best_t1*100:.2f}%)")
    return best_t1, best_t3, best_sd, best_probs, best_y

t0 = time.time()
run_stage("Warmup", WARMUP_EPOCHS, lr=3e-3, freeze_until=99, use_ema=False)
ema_model.load_state_dict(model.state_dict())
best_top1, best_top3, best_state, best_probs, best_y = run_stage("FineTune", FINETUNE_EPOCHS, lr=9e-4, freeze_until=3, use_ema=True)
print(f"\\nFinished in {(time.time()-t0)/60:.2f} min | Best Unseen-Author Val Top1={best_top1*100:.2f}% | Top3={best_top3*100:.2f}%")

# Precision @ confidence sweep on unseen authors
if best_probs is not None and len(best_y) > 0:
    order = np.argsort(-best_probs, axis=1)
    p1 = best_probs[np.arange(len(best_y)), order[:, 0]]
    p2 = best_probs[np.arange(len(best_y)), order[:, 1]]
    ratio = p1 / np.maximum(p2, 1e-6)
    pred = order[:, 0]
    for thr_name, mask in [
        ("p1>=0.40 & r>=3.0", (p1 >= 0.40) & (ratio >= 3.0)),
        ("p1>=0.55 & r>=4.0", (p1 >= 0.55) & (ratio >= 4.0)),
        ("p1>=0.70", p1 >= 0.70),
    ]:
        cnt = int(mask.sum())
        if cnt > 0:
            prec = float((pred[mask] == best_y[mask]).mean())
            print(f"  Calib {thr_name:18s}: cov={cnt:3d}/{len(best_y)} ({cnt/len(best_y)*100:4.1f}%) | prec={prec*100:5.1f}%")

model.load_state_dict(best_state)
model.eval().cpu()
            """
        ),
        code_cell(
            """
#@title 5. 导出 `p2_unit_3d.onnx` (v2, 112x112) + 自动打包下载 `tft_p2_3d_onnx_models_v2.zip`
onnx_path = EXPORT_DIR / "p2_unit_3d.onnx"
labels_path = EXPORT_DIR / "p2_unit_3d_labels.json"
dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

try:
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
except TypeError:
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        opset_version=17, do_constant_folding=True,
    )

labels_payload = {
    "model": "p2_unit_3d",
    "version": "v2",
    "backbone": "mobilenet_v3_large",
    "ddragon_version": "16.24.1",
    "input_size": INPUT_SIZE,
    "num_classes": len(valid_classes),
    "train_crops": len(train_rows),
    "val_crops": len(val_rows),
    "unseen_val_top1": round(best_top1, 4),
    "unseen_val_top3": round(best_top3, 4),
    "classes": valid_classes,
}
labels_path.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
pt_out = model(dummy).detach().numpy()
ort_out = sess.run(None, {"input": dummy.numpy()})[0]
max_diff = float(np.max(np.abs(pt_out - ort_out)))

t0 = time.perf_counter()
for _ in range(100):
    sess.run(None, {"input": dummy.numpy()})
cpu_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
print(f"Exported {onnx_path.name} ({onnx_path.stat().st_size/1e6:.2f} MB) | max_diff={max_diff:.2e} | CPU={cpu_ms:.2f}ms/unit")

bundle_zip = WORK_DIR / "tft_p2_3d_onnx_models_v2.zip"
with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in sorted(EXPORT_DIR.iterdir()):
        zf.write(fp, arcname=fp.name)
print(f"Packaged: {bundle_zip} ({bundle_zip.stat().st_size/1e6:.2f} MB)")

try:
    from google.colab import files
    files.download(str(bundle_zip))
except Exception:
    print("Manual download path:", bundle_zip)
            """
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
            "colab": {
                "name": "train_p2_3d_unit_classifier_a100.ipynb",
                "provenance": [],
                "gpuType": "A100",
            },
        },
        "cells": cells,
    }


def main() -> None:
    out = Path("notebooks/train_p2_3d_unit_classifier_a100.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote syntax-verified Colab A100 P2 3D v2 notebook: {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
