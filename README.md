# TFT-LiveCoach (CN PC Teamfight Tactics Set 19 Real-Time AI Coach)

[![Open In Colab (A100 P1 Training)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hotwinds733/tft-livecoach/blob/main/notebooks/train_p1_icon_classifier_a100.ipynb)

Pure-vision, read-only real-time AI coach for **CN PC Teamfight Tactics (国服《云顶之弈》端游 S19 棱彩音乐盛典)** — zero 金铲铲之战.

- **Phase 1 (P0 `v3.3.1`)**: Officially signed off (`PASS`) across 12 PC authors (495 frames) and 4.0Hz real-time stress benchmarks (`0` dropped frames, `0` false positives, all event P95 `< 450ms`). See [PHASE_1_2_1_REVIEW.md](PHASE_1_2_1_REVIEW.md).
- **Phase 2 (P1)**: Item Bench (10 slots) + Traits Panel + Augment 3-Choice Modal (`src/tft_livecoach/vision/p1_recognizer.py`) with ONNX Runtime MobileNetV3 icon classifiers trained via [`notebooks/train_p1_icon_classifier_a100.ipynb`](notebooks/train_p1_icon_classifier_a100.ipynb).

## Core Principles
- **Pure-pixel read-only**: Never reads game memory, injects into game processes, or simulates keyboard/mouse input.
- **Unified `FrameSource` abstraction**: `VideoSource` (MP4 replay), `ImageSource` (single frame/dir debugging), and `WindowsCaptureSource` (interface stub deferred until Windows 11 integration).
- **Explicit Epistemic States**: Every observation and state snapshot separates `observed`, `inferred`, and `unknown`.
- **Strictly Causal Simulation**: Frame at timestamp `t` may only access observations at timestamps `<= t`.

## Quick Start (macOS / Linux)

```bash
cd tft-livecoach
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Sync latest Riot Data Dragon zh_CN Set catalog & icons
tft-livecoach sync-catalog --icons

# 2. Launch interactive Video Analysis & ROI Studio (http://127.0.0.1:8765)
tft-livecoach studio --video data/videos/your_match.mp4

# 3. Run strictly causal replay simulation on a local MP4
tft-livecoach replay --video data/videos/your_match.mp4 --step-sec 2.0 --verbose

# 4. Run independent test-set evaluation & hardware benchmark
tft-livecoach eval --annotations data/annotations/p0_ground_truth.json --split test

# 5. Run unit tests
pytest -v
```

## Phase 1 Acceptance Report
See [PHASE_1_REVIEW.md](PHASE_1_REVIEW.md) for complete experiment details, candidate Bilibili S19 videos, real recognition logs, accuracy/latency/resource benchmarks, failure analysis, and open questions for Codex review.
