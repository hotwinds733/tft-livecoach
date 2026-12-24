"""Generate the ready-to-run Google Colab A100 training notebook for P2 real 3D champion classification."""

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
# TFT-LiveCoach Phase 2 (P2) — Google Colab A100 真实 3D 棋子视觉分类训练本

> **目标游戏**：国服《云顶之弈（Teamfight Tactics）》PC 端游 Set 19（棱彩音乐盛典）— **100% 真实端游 3D 棋子切片，零 2D 头像替代，零金铲铲**  
> **数据来源**：由 [`harvest_p2_3d_sprites.py`](https://github.com/hotwinds733/tft-livecoach/blob/main/scripts/harvest_p2_3d_sprites.py) 通过 **严格 1 对 1 商店买牌→备战席因果绑定** 从 13 段纯 PC 端游实战录像全自动收割，且**严格按作者/对局划分 `train/` 与 `val/`（零同局泄漏）**。  
> **推荐运行时**：Google Colab **A100 GPU**（`代码执行程序 -> 更改运行时类型 -> A100 GPU`），总耗时约 **3~5 分钟**  
> **产出模型**（放入本地 `tft-livecoach/models/p2/`，[`P2BoardRecognizer`](https://github.com/hotwinds733/tft-livecoach/blob/main/src/tft_livecoach/vision/p2_recognizer.py) 启动即自动加载）：
> - `p2_unit_3d.onnx` + `p2_unit_3d_labels.json`（MobileNetV3-Large, 96×96 输入, 本地 CPU `< 2.5ms/棋子`）
            """
        ),
        code_cell(
            """
#@title 1. 检查 A100 GPU 与安装依赖
!nvidia-smi
!pip -q install -U onnx onnxscript onnxruntime opencv-python-headless pillow tqdm

import os, json, math, time, random, zipfile, urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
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

WORK_DIR = Path("/content/tft_p2_3d_train")
DATA_DIR = WORK_DIR / "dataset"
EXPORT_DIR = WORK_DIR / "export_models_p2"
for d in (DATA_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
            """
        ),
        code_cell(
            """
#@title 2. 一键拉取真实 PC 端游 3D 棋子切片数据集（零上传）
DATASET_URL = "https://raw.githubusercontent.com/hotwinds733/tft-livecoach/datasets/p2_3d_real_dataset.zip"  #@param {type:"string"}
MIN_TRAIN_SAMPLES_PER_CLASS = 2  #@param {type:"integer"}

zip_fp = WORK_DIR / "p2_3d_real_dataset.zip"
if not zip_fp.exists():
    print("Downloading harvested 3D dataset from:", DATASET_URL)
    req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "TFT-LiveCoach-Colab/0.2"})
    with urllib.request.urlopen(req, timeout=60) as r:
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

print(f"Classes (>= {MIN_TRAIN_SAMPLES_PER_CLASS} train crops): {len(valid_classes)}")
print(f"Train crops: {len(train_rows)} | Unseen-Author Val crops: {len(val_rows)}")
print("Top 10 champions in train:", train_counts.most_common(10))
            """
        ),
        code_cell(
            """
#@title 3. 构建真实 3D 棋子增强数据集（含水平翻转、跨棋盘光色扰动、局部遮挡）
INPUT_SIZE = 96

train_tf = T.Compose([
    T.RandomResizedCrop(INPUT_SIZE, scale=(0.76, 1.0), ratio=(0.85, 1.15)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.ColorJitter(brightness=0.30, contrast=0.28, saturation=0.28, hue=0.04),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.25, scale=(0.03, 0.16)),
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

# Mild square-root inverse class balancing so rare 4/5-cost champs are not drowned out by 1-cost champs
cls_freq = Counter(y for _, y in train_ds.samples)
sample_weights = [1.0 / math.sqrt(cls_freq[y]) for _, y in train_ds.samples]
sampler = WeightedRandomSampler(sample_weights, num_samples=max(len(train_ds) * 3, 4096), replacement=True)

BATCH_SIZE = 128 if torch.cuda.is_available() else 32
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
print(f"DataLoaders ready: train={len(train_ds)} (oversampled {len(sampler)}/ep) | val={len(val_ds)}")
            """
        ),
        code_cell(
            """
#@title 4. 两阶段微调 MobileNetV3-Large（防小样本过拟合，A100 约 3 分钟）
WARMUP_EPOCHS = 6  #@param {type:"integer"}
FINETUNE_EPOCHS = 30  #@param {type:"integer"}

model = tv_models.mobilenet_v3_large(weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT)
in_f = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_f, len(valid_classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.10)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda" and AMP_DTYPE == torch.float16))

def evaluate(net):
    net.eval()
    top1, top3, n = 0, 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = net(x)
            k = min(3, logits.size(1))
            _, pred_k = logits.topk(k, dim=1)
            top1 += int((pred_k[:, 0] == y).sum().item())
            top3 += int((pred_k == y.unsqueeze(1)).any(dim=1).sum().item())
            n += x.size(0)
    return top1 / max(n, 1), top3 / max(n, 1)

def run_stage(stage_name, epochs, lr, freeze_until):
    for i, layer in enumerate(model.features):
        req = (i >= freeze_until)
        for p in layer.parameters():
            p.requires_grad = req
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_t1, best_t3, best_sd = -1.0, -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        tr_ok, tr_n, tr_loss = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tr_loss += float(loss.item()) * x.size(0)
            tr_ok += int((logits.argmax(1) == y).sum().item())
            tr_n += x.size(0)
        sched.step()

        t1, t3 = evaluate(model)
        if t1 > best_t1 or (t1 == best_t1 and t3 > best_t3):
            best_t1, best_t3 = t1, t3
            best_sd = {k: v.cpu() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[{stage_name}] Ep {ep:02d}/{epochs} | loss={tr_loss/tr_n:.3f} train={tr_ok/tr_n*100:.1f}% | unseen_val Top1={t1*100:.2f}% Top3={t3*100:.2f}% (best={best_t1*100:.2f}%)")
    return best_t1, best_t3, best_sd

t0 = time.time()
# Stage 1: freeze entire backbone, train classifier head only
run_stage("Warmup", WARMUP_EPOCHS, lr=3e-3, freeze_until=99)
# Stage 2: keep early convs (0..3) frozen for arena-skin generalization, fine-tune semantic blocks 4..16!
best_top1, best_top3, best_state = run_stage("FineTune", FINETUNE_EPOCHS, lr=8e-4, freeze_until=4)
print(f"\\nFinished in {(time.time()-t0)/60:.2f} min | Best Unseen-Author Val Top1={best_top1*100:.2f}% | Top3={best_top3*100:.2f}%")
model.load_state_dict(best_state)
model.eval().cpu()
            """
        ),
        code_cell(
            """
#@title 5. 导出 `p2_unit_3d.onnx` + 校验 CPU 延迟 + 自动打包下载 `tft_p2_3d_onnx_models.zip`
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
    "backbone": "mobilenet_v3_large",
    "ddragon_version": "16.24.1",
    "input_size": INPUT_SIZE,
    "num_classes": len(valid_classes),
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

bundle_zip = WORK_DIR / "tft_p2_3d_onnx_models.zip"
with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in sorted(EXPORT_DIR.iterdir()):
        zf.write(fp, arcname=fp.name)
print(f"Packaged: {bundle_zip} ({bundle_zip.stat().st_size/1e6:.2f} MB) -> 解压到 tft-livecoach/models/p2/ 即可生效！")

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
    print(f"Wrote syntax-verified Colab A100 P2 3D notebook: {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
