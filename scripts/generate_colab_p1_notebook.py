"""Generate the ready-to-run Google Colab A100 training notebook for TFT-LiveCoach P1 icons."""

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
    # Syntax-verify every Python cell (ignoring Colab `!` shell magic lines)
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
# TFT-LiveCoach Phase 2 (P1) — Google Colab A100 图标分类模型一键训练管线

> **目标游戏**：国服《云顶之弈（Teamfight Tactics）》PC 端游 Set 19（棱彩音乐盛典，Data Dragon `16.24.1` zh_CN）— **100% 端游，零金铲铲**  
> **推荐运行时**：Google Colab **A100 GPU**（`Runtime -> Change runtime type -> A100 GPU`），总耗时约 **8~12 分钟**  
> **产出模型**（可直接放入本地 `tft-livecoach/models/p1/`，`P1Recognizer` 自动加载，CPU 单槽推理 `< 2ms`）：
> 1. `p1_item_icon.onnx` + `p1_item_labels.json`（171 类 = 170 件 Set 19 官方散件/成装/纹章/神器/消耗品 + `EMPTY` 空槽）
> 2. `p1_augment_icon.onnx` + `p1_augment_labels.json`（346 类 Set 19 官方强化符文图标，与本地 OCR 标题双模态融合，解决 `一二二三` 等细笔画及 `I/II/III` 阶数歧义）

### 使用步骤
1. 在 Colab 右上角切换到 **A100 GPU**（若无 A100，L4 / T4 亦可运行，会自动适配精度）。
2. 点击顶部菜单 **`Runtime -> Run all`**（无需提前上传任何数据集，脚本自动从 Riot 官方 Data Dragon 拉取全量 Set 19 高清图标）。
3. *(可选)* 在 Cell 2 中上传本地导出的 `p1_real_val_crops.zip`（真实 PC 对局视频切片），即可在训练结束后看到**真实游戏画面的实测准确率**。
4. 运行结束后自动下载 `tft_p1_onnx_models.zip`，解压到本地项目 `tft-livecoach/models/p1/` 即可生效！
            """
        ),
        code_cell(
            """
#@title 1. 检查 A100 GPU 与安装依赖
!nvidia-smi
!pip -q install -U onnx onnxscript onnxruntime opencv-python-headless pillow tqdm

import os, json, math, time, random, zipfile, hashlib, urllib.request, urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tv_models
import onnxruntime as ort
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
print(f"Device: {DEVICE} | AMP dtype: {AMP_DTYPE} | PyTorch: {torch.__version__}")

WORK_DIR = Path("/content/tft_p1_train")
ASSETS_DIR = WORK_DIR / "ddragon"
EXPORT_DIR = WORK_DIR / "export_models_p1"
REAL_VAL_DIR = WORK_DIR / "real_val_crops"
for d in (ASSETS_DIR, EXPORT_DIR, REAL_VAL_DIR):
    d.mkdir(parents=True, exist_ok=True)
            """
        ),
        code_cell(
            """
#@title 2. 自动拉取 Riot Data Dragon Set 19 官方图标（零上传）+ 可选挂载真实视频验证集
DDRAGON_VERSION = "16.24.1"  #@param {type:"string"}
UPLOAD_REAL_VAL_ZIP = False  #@param {type:"boolean"}
HEADERS = {"User-Agent": "TFT-LiveCoach-Colab/0.2"}

def fetch_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

for fn in ["tft-item.json", "tft-augments.json"]:
    dst = ASSETS_DIR / fn
    if not dst.exists():
        url = f"https://ddragon.leagueoflegends.com/cdn/{DDRAGON_VERSION}/data/zh_CN/{fn}"
        dst.write_bytes(fetch_bytes(url, timeout=30))
print("Loaded JSON manifests.")

def download_group(json_fn: str, default_group: str, out_sub: str) -> dict:
    raw = json.loads((ASSETS_DIR / json_fn).read_text(encoding="utf-8"))
    ver = raw.get("version", DDRAGON_VERSION)
    out_dir = ASSETS_DIR / out_sub
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    tasks = []
    for eid, info in raw["data"].items():
        fname = (info.get("image") or {}).get("full", "")
        grp = (info.get("image") or {}).get("group", default_group)
        if not fname:
            continue
        dst = out_dir / fname
        entries[eid] = {"name": info.get("name", ""), "path": dst}
        if not dst.exists() or dst.stat().st_size < 100:
            encoded = urllib.parse.quote(fname, safe="._-")
            url = f"https://ddragon.leagueoflegends.com/cdn/{ver}/img/{grp}/{encoded}"
            tasks.append((url, dst))

    def _dl(url_dst):
        url, dst = url_dst
        try:
            b = fetch_bytes(url, timeout=15)
            if len(b) > 100:
                dst.write_bytes(b)
                return True
        except Exception:
            return False
        return False

    if tasks:
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(tqdm(pool.map(_dl, tasks), total=len(tasks), desc=f"Downloading {out_sub}"))

    valid = {k: v for k, v in entries.items() if v["path"].exists() and v["path"].stat().st_size > 100}
    print(f"[{out_sub}] available={len(valid)}/{len(entries)}")
    return valid

ITEM_CATALOG = download_group("tft-item.json", "tft-item", "icons_items")
AUG_CATALOG = download_group("tft-augments.json", "tft-augment", "icons_augments")

if UPLOAD_REAL_VAL_ZIP:
    from google.colab import files
    uploaded = files.upload()
    for fn in uploaded:
        if fn.endswith(".zip"):
            with zipfile.ZipFile(fn, "r") as zf:
                zf.extractall(REAL_VAL_DIR)
            print("Extracted real validation crops to:", REAL_VAL_DIR)
            """
        ),
        code_cell(
            """
#@title 3. 真实 PC Set 19 域增强数据集生成器（贴合真实 720p/1080p 端游画面）
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def _to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1)))

def _jpeg_and_downscale(rgb: np.ndarray, out_size: int, min_sim: int = 24, max_sim: int = 56) -> np.ndarray:
    if random.random() < 0.85:
        sim_sz = random.randint(min_sim, max_sim)
        small = cv2.resize(rgb, (sim_sz, sim_sz), interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(small, (out_size, out_size), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if random.random() < 0.65:
        q = random.randint(45, 92)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            rgb = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return rgb

def _draw_stack_badge(rgb: np.ndarray) -> np.ndarray:
    \"\"\"Simulate Set 19 PC top-left orange/gold consumable stack badge ('2'..'9', e.g. Remover x5/x7).\"\"\"
    h, w = rgb.shape[:2]
    out = rgb.copy()
    bw = int(w * random.uniform(0.30, 0.42))
    bh = int(h * random.uniform(0.30, 0.42))
    # Dark pill + warm orange/gold rim + bright digit
    cv2.rectangle(out, (1, 1), (bw, bh), (24, 18, 12), -1)
    rim = (random.randint(200, 255), random.randint(135, 195), random.randint(25, 70))
    cv2.rectangle(out, (1, 1), (bw, bh), rim, 1)
    digit = str(random.randint(1, 9))
    scale = max(0.35, h / 95.0 * random.uniform(0.85, 1.15))
    cv2.putText(out, digit, (3, bh - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 225, 110), 1, cv2.LINE_AA)
    return out


class SyntheticItemBenchDataset(Dataset):
    \"\"\"On-the-fly realistic Set 19 2D Item Bench crops (170 official items + EMPTY).\"\"\"

    def __init__(self, catalog: dict, samples_per_class: int = 160, input_size: int = 64, is_val: bool = False):
        self.input_size = input_size
        self.is_val = is_val
        self.classes = sorted(catalog.keys()) + ["EMPTY"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples_per_class = samples_per_class
        self.icons_rgb = {}
        for cid, info in catalog.items():
            im = cv2.imread(str(info["path"]), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            if im.ndim == 3 and im.shape[2] == 4:
                a = im[:, :, 3:4].astype(np.float32) / 255.0
                bg = np.full((im.shape[0], im.shape[1], 3), 12.0, dtype=np.float32)
                bgr = (im[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)).astype(np.uint8)
            else:
                bgr = im[:, :, :3]
            self.icons_rgb[cid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __len__(self) -> int:
        return len(self.classes) * self.samples_per_class

    def _synth_empty(self) -> np.ndarray:
        s = self.input_size
        base = random.randint(0, 22)
        img = np.full((s, s, 3), base, dtype=np.float32)
        img += np.random.normal(0, random.uniform(0.5, 4.5), img.shape)
        # Subtle dark teal/gold UI frame border
        img = np.clip(img, 0, 255).astype(np.uint8)
        bcol = (random.randint(25, 65), random.randint(35, 75), random.randint(30, 65))
        cv2.rectangle(img, (0, 0), (s - 1, s - 1), bcol, random.randint(1, 3))
        return img

    def _synth_item(self, cid: str) -> np.ndarray:
        src = self.icons_rgb[cid]
        s = self.input_size
        # Tight padding (2..7%) matches exact real PC Item Bench slot crop geometry
        pad = max(2, int(src.shape[0] * random.uniform(0.02, 0.07)))
        bcol = (random.randint(10, 45), random.randint(16, 55), random.randint(15, 50))
        padded = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bcol)
        ph, pw = padded.shape[:2]
        crop_scale = random.uniform(0.92, 1.05)
        cw = min(pw, int(src.shape[1] * crop_scale))
        ch = min(ph, int(src.shape[0] * crop_scale))
        x0 = random.randint(0, max(0, pw - cw))
        y0 = random.randint(0, max(0, ph - ch))
        crop = padded[y0 : y0 + ch, x0 : x0 + cw]
        rgb = cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA)

        # Simulate Set 19 dark outer border
        if random.random() < 0.85:
            rim = (random.randint(35, 95), random.randint(45, 105), random.randint(30, 80))
            cv2.rectangle(rgb, (0, 0), (s - 1, s - 1), rim, random.randint(1, 2))

        # Simulate top-left orange stack count badge (high prob on consumables, low on regular items)
        badge_prob = 0.72 if ("Consumable" in cid or "Reforger" in cid) else 0.08
        if random.random() < badge_prob:
            rgb = _draw_stack_badge(rgb)

        # Simulate modal dimming (Augment/Anvil overlay) + brightness/contrast/gamma jitter
        alpha = random.uniform(0.32, 1.18)
        beta = random.uniform(-10, 12)
        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Slight HSV saturation/hue jitter (video encoder color shift)
        if random.random() < 0.55:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-3.5, 3.5)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0, 255)
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        rgb = _jpeg_and_downscale(rgb, s, min_sim=26, max_sim=48)
        if random.random() < 0.25:
            rgb = cv2.GaussianBlur(rgb, (3, 3), random.uniform(0.3, 0.8))
        return rgb

    def __getitem__(self, idx: int):
        cls_idx = idx % len(self.classes)
        cid = self.classes[cls_idx]
        rgb = self._synth_empty() if cid == "EMPTY" else self._synth_item(cid)
        return _to_tensor(rgb), cls_idx


class SyntheticAugmentIconDataset(Dataset):
    \"\"\"On-the-fly realistic Set 19 Augment card icon crops (MD5-deduped visual clusters, >97% ceiling).\"\"\"

    def __init__(self, catalog: dict, samples_per_class: int = 80, input_size: int = 96):
        self.input_size = input_size
        self.samples_per_class = samples_per_class
        by_md5 = defaultdict(list)
        md5_to_path = {}
        for aid, info in sorted(catalog.items()):
            p = info["path"]
            h = hashlib.md5(p.read_bytes()).hexdigest()
            by_md5[h].append(aid)
            md5_to_path[h] = p

        self.icons_rgba = {}
        self.group_to_ids = {}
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
            self.icons_rgba[rep_id] = cv2.resize(rgba, (128, 128), interpolation=cv2.INTER_AREA)
            self.group_to_ids[rep_id] = aids
        self.classes = sorted(self.icons_rgba.keys())

    def __len__(self) -> int:
        return len(self.classes) * self.samples_per_class

    def _synth_augment(self, aid: str) -> np.ndarray:
        rgba = self.icons_rgba[aid]
        s = self.input_size
        # Set 19 loudspeaker card dark indigo/black dotted interior
        bg = np.zeros((128, 128, 3), dtype=np.float32)
        bg[:, :, 0] = random.uniform(4, 18)
        bg[:, :, 1] = random.uniform(4, 18)
        bg[:, :, 2] = random.uniform(10, 34)

        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        fg = rgba[:, :, :3].astype(np.float32)

        # Tier color modulation (matches real Silver / Gold / Prismatic card rendering)
        tier_mode = random.choice(["raw", "silver", "gold", "prismatic"])
        lum = (0.299 * fg[:, :, 0] + 0.587 * fg[:, :, 1] + 0.114 * fg[:, :, 2])[..., None]
        if tier_mode == "silver":
            tint = np.array([0.84, 0.88, 0.96], dtype=np.float32) * random.uniform(0.85, 1.15)
            fg = np.clip(0.35 * fg + 0.65 * lum * tint, 0, 255)
        elif tier_mode == "gold":
            tint = np.array([1.15, 0.88, 0.22], dtype=np.float32) * random.uniform(0.85, 1.15)
            fg = np.clip(0.25 * fg + 0.75 * lum * tint, 0, 255)
        elif tier_mode == "prismatic":
            # Bright white core + purple/magenta glow halo
            glow = cv2.GaussianBlur(alpha[:, :, 0], (15, 15), 4.0)[..., None]
            glow_col = np.array([random.uniform(155, 220), random.uniform(60, 120), random.uniform(210, 255)], dtype=np.float32)
            bg = np.clip(bg + glow * glow_col * 0.55, 0, 255)
            fg = np.clip(lum * np.array([1.05, 0.96, 1.08], dtype=np.float32) + 25.0, 0, 255)

        comp = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

        # Random scale & translation jitter (matches hovered vs unhovered cards)
        scale = random.uniform(0.76, 1.08)
        tx = random.uniform(-10, 10)
        ty = random.uniform(-10, 10)
        M = np.array([[scale, 0, (1 - scale) * 64 + tx], [0, scale, (1 - scale) * 64 + ty]], dtype=np.float32)
        warped = cv2.warpAffine(comp, M, (128, 128), borderValue=(10, 10, 24))
        rgb = cv2.resize(warped, (s, s), interpolation=cv2.INTER_AREA)

        # Brightness/contrast + 720p compression blur
        rgb = np.clip(rgb.astype(np.float32) * random.uniform(0.75, 1.20) + random.uniform(-8, 10), 0, 255).astype(np.uint8)
        rgb = _jpeg_and_downscale(rgb, s, min_sim=48, max_sim=96)
        return rgb

    def __getitem__(self, idx: int):
        cls_idx = idx % len(self.classes)
        rgb = self._synth_augment(self.classes[cls_idx])
        return _to_tensor(rgb), cls_idx

print("Datasets ready:", len(ITEM_CATALOG) + 1, "item classes |", len(AUG_CATALOG), "raw augments")
            """
        ),
        code_cell(
            """
#@title 4. 通用 A100 混合精度训练与 ONNX 导出工具函数
def build_mobilenetv3(num_classes: int) -> nn.Module:
    model = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model

def train_and_export(
    name: str,
    train_ds: Dataset,
    val_ds: Dataset,
    classes: list,
    input_size: int,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    num_workers: int = 4,
    extra_meta: dict = None,
):
    print(f"\\n========== Training {name} ({len(classes)} classes, {input_size}x{input_size}, {epochs} epochs) ==========")
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    model = build_mobilenetv3(len(classes)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda" and AMP_DTYPE == torch.float16))

    best_acc = 0.0
    best_state = None
    t_all = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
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
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                    logits = model(x)
                va_ok += int((logits.argmax(1) == y).sum().item())
                va_n += x.size(0)
        va_acc = va_ok / max(va_n, 1)
        if va_acc >= best_acc:
            best_acc = va_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs} | train_loss={tr_loss/tr_n:.4f} "
                f"train_acc={tr_ok/tr_n*100:.2f}% | val_acc={va_acc*100:.2f}% (best={best_acc*100:.2f}%)"
            )

    print(f"Finished {name} in {(time.time() - t_all)/60:.2f} min | Best Val Acc: {best_acc*100:.2f}%")
    model.load_state_dict(best_state)
    model.eval().cpu()

    # Export ONNX (opset 17, static batch=1 for minimal CPU overhead)
    onnx_path = EXPORT_DIR / f"{name}.onnx"
    labels_path = EXPORT_DIR / f"{name.replace('_icon', '_labels')}.json"
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    try:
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
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
        )
    labels_payload = {
        "model": name,
        "ddragon_version": DDRAGON_VERSION,
        "input_size": input_size,
        "num_classes": len(classes),
        "best_synth_val_acc": round(best_acc, 4),
        "classes": classes,
    }
    if extra_meta:
        labels_payload.update(extra_meta)
    labels_path.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify ONNX Runtime parity + measure CPU single-crop latency
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    pt_out = model(dummy).detach().numpy()
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, {"input": dummy.numpy()})
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    print(f"Exported {onnx_path.name} ({onnx_path.stat().st_size/1e6:.2f} MB) | max_diff={max_diff:.2e} | CPU latency={cpu_ms:.2f} ms/crop")
    return onnx_path, labels_path
            """
        ),
        code_cell(
            """
#@title 5. 训练模型 1：备战区装备图标分类器 (`p1_item_icon.onnx`, 171 类, A100 约 4 分钟)
ITEM_EPOCHS = 22  #@param {type:"integer"}
ITEM_SAMPLES_PER_CLASS = 160  #@param {type:"integer"}
BATCH_SIZE = 512 if torch.cuda.is_available() else 64

item_train_ds = SyntheticItemBenchDataset(ITEM_CATALOG, samples_per_class=ITEM_SAMPLES_PER_CLASS, input_size=64)
item_val_ds = SyntheticItemBenchDataset(ITEM_CATALOG, samples_per_class=12, input_size=64, is_val=True)

item_onnx, item_labels = train_and_export(
    name="p1_item_icon",
    train_ds=item_train_ds,
    val_ds=item_val_ds,
    classes=item_train_ds.classes,
    input_size=64,
    epochs=ITEM_EPOCHS,
    batch_size=BATCH_SIZE,
    lr=2.5e-3,
)
            """
        ),
        code_cell(
            """
#@title 6. 训练模型 2：海克斯强化符文图标分类器 (`p1_augment_icon.onnx`, 295 视觉簇, A100 约 5 分钟)
AUG_EPOCHS = 22  #@param {type:"integer"}
AUG_SAMPLES_PER_CLASS = 90  #@param {type:"integer"}

aug_train_ds = SyntheticAugmentIconDataset(AUG_CATALOG, samples_per_class=AUG_SAMPLES_PER_CLASS, input_size=96)
aug_val_ds = SyntheticAugmentIconDataset(AUG_CATALOG, samples_per_class=8, input_size=96)

aug_onnx, aug_labels = train_and_export(
    name="p1_augment_icon",
    train_ds=aug_train_ds,
    val_ds=aug_val_ds,
    classes=aug_train_ds.classes,
    input_size=96,
    epochs=AUG_EPOCHS,
    batch_size=BATCH_SIZE,
    lr=2.5e-3,
    extra_meta={"group_to_ids": aug_train_ds.group_to_ids},
)
            """
        ),
        code_cell(
            """
#@title 7. （可选）用真实 PC 对局切片验真 + 打包下载 `tft_p1_onnx_models.zip`
def eval_real_crops(onnx_path: Path, labels_path: Path, crops_dir: Path, title: str):
    manifest_fp = crops_dir / "manifest.json"
    if not manifest_fp.exists():
        print(f"[{title}] No real crops manifest found at {manifest_fp} (skipped).")
        return
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    classes = meta["classes"]
    group_to_ids = meta.get("group_to_ids", {})
    all_known = set(classes)
    for ms in group_to_ids.values():
        all_known.update(ms)
    sz = int(meta["input_size"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    rows = json.loads(manifest_fp.read_text(encoding="utf-8"))
    ok, total = 0, 0
    for r in rows:
        gt = r.get("gt_id")
        if not gt or gt not in all_known:
            continue
        im = cv2.imread(str(crops_dir / r["file"]))
        if im is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = _to_tensor(rgb).unsqueeze(0).numpy()
        logits = sess.run(None, {in_name: x})[0][0]
        pred = classes[int(np.argmax(logits))]
        members = group_to_ids.get(pred, [pred])
        total += 1
        if gt in members:
            ok += 1
        else:
            print(f"  MISS {r['file']}: gt={gt} pred={pred}")
    if total:
        print(f"[{title}] Real PC Video Accuracy: {ok}/{total} ({ok/total*100:.2f}%)")

eval_real_crops(item_onnx, item_labels, REAL_VAL_DIR / "items", "Items")
eval_real_crops(aug_onnx, aug_labels, REAL_VAL_DIR / "augments", "Augments")

bundle_zip = WORK_DIR / "tft_p1_onnx_models.zip"
with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in sorted(EXPORT_DIR.iterdir()):
        zf.write(fp, arcname=fp.name)
print(f"\\nPackaged bundle: {bundle_zip} ({bundle_zip.stat().st_size/1e6:.2f} MB)")
print("解压到你的项目目录: tft-livecoach/models/p1/  (P1Recognizer 启动时会自动识别并启用 ONNX 推理)")

try:
    from google.colab import files
    files.download(str(bundle_zip))
except Exception:
    print("Not running inside interactive Colab browser; download manually from:", bundle_zip)
            """
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "accelerator": "GPU",
            "colab": {
                "name": "train_p1_icon_classifier_a100.ipynb",
                "provenance": [],
                "gpuType": "A100",
            },
        },
        "cells": cells,
    }


def main() -> None:
    out = Path("notebooks/train_p1_icon_classifier_a100.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote syntax-verified Colab A100 notebook: {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
