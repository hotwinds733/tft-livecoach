# TFT-LiveCoach Phase 1.2 评测与独立冷启动红队审查报告（PHASE_1_2_REVIEW）

> **项目定位锁定**：100% 仅面向国服《云顶之弈》PC 端游（Set 19），彻底排除一切《金铲铲之战》素材。  
> **基线保留**：[`p0_recognizer_v23.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer_v23.py) 与 [`p0_recognizer_v3.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer_v3.py) 均原样保留；[`p0_recognizer.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py)（v3.1）在下载新盲测视频前已冻结，SHA-256 = `5baa9455f48810be116eeeaad9936be4b7d59d94f3957be0c10af95581f7b32e`。  
> **红队裁决**：**`REJECT（先修 4 项 P0 根因再进 P1）`**——独立冷启动红队审查子代理核验了全部源码、零泄漏与原始日志，确认多项指标达标并大幅改进，但同时暴露了 **HP 盲测 95%（低于 98% 线）** 与 **Dirty-ROI 缓存击穿因果双帧确认** 两项硬阻塞缺陷。

---

## 1. Phase 1.2（v3.1）四大定向改进回顾

1. **金币 `0` 映射**：在 `_recognize_gold` 中将 `。→ 0`，解决 0 金币被 RapidOCR 读作中文句号导致拒识的问题。
2. **血量单位数防截断补读**：在 `_ocr_hp_pill_at_row` 中补齐 `i → 1`，当早期彩图变体读出 `<10` 单位数时先与二值白字变体交叉核验，消除 `71 → 1 / 7i.` 截断。
3. **亮度无关商店空槽判定**：以 `art mean_v < 26, std_v < 12, name_bar p95 < 55` 替代易受亮画面偏色干扰的 Canny/HSV 饱和度阈值。
4. **因果 Dirty-ROI 分块缓存（`enable_dirty_roi_cache=True`）**：对连续视频流按 ROI 缩略图差分跳过未变动区域 OCR（单帧评测默认 `False` 保持纯净无缓存）。

---

## 2. 全新零接触双作者盲测成绩（100 帧，500 商店槽）

- **全新零接触 PC 端游作者**（与前 6 位作者 `黑黑黑黑莲`、`图慎超了`、`云顶小广z`、`Miyuea`、`图图的直播日常`、`乱斗收徒哥` 零重叠，已由红队独立交叉验证）：
  - `T梦加油呀`（`BV1GsUUzcEay`，1280×720，无弹幕干净 PC 端游，含 17 帧右键英雄详情面板遮挡）— 50 帧均匀采样
  - `落希loki / 香菇滑鸡`（`BV1U4UZzSEUM`，1280×720，PC 端游含直播聊天框与弹幕，含 10 帧伤害面板、3 帧英雄详情面板）— 50 帧均匀采样
  - *(注：候选中误下到的金铲铲/攻略视频 `azhu_1`/`zeizei_1`/`haima_1`/`zhuxing_1` 均在首帧目检即删除，未进入任何标注与评测，旧清单残留项亦已清理。)*

| 指标 | 验收目标 | v2.3（新盲测 100 帧） | v3（新盲测 100 帧） | **冻结 v3.1（新盲测 100 帧）** | 分作者（`T梦加油呀` / `落希loki`） | 红队判定 |
|---|---:|---:|---:|---:|---|:---:|
| 回合 `stage` | ≥99% | 100/100 (100.0%) | 100/100 (100.0%) | **100/100 (100.0%)** | 50/50 / 50/50 | ✅ PASS |
| 金币 `gold` | ≥99% | 95/100 (95.0%) | 95/100 (95.0%) | **100/100 (100.0%)** *(5 例 `0` 金币全命中)* | 50/50 / 50/50 | ✅ PASS |
| 等级 `level` | ≥99% | 100/100 (100.0%) | 100/100 (100.0%) | **100/100 (100.0%)** | 50/50 / 50/50 | ✅ PASS |
| **血量 `hp`** | ≥98% | 94/100 (94.0%) | 95/100 (95.0%) | **95/100 (95.0%)** *(rej=3, err=2)* | **50/50 (100%) / 45/50 (90.0%)** | ❌ **FAIL** |
| 商店单槽 `shop_slot` | ≥98% | 492/500 (98.4%) | 492/500 (98.4%) | **493/500 (98.60%)** *(rej=7, err=0)* | 244/250 / 249/250 | ✅ PASS |
| 商店可见卡名 `shop_visible_champ` | ≥98% | 355/362 (98.07%) | 355/362 (98.07%) | **355/362 (98.07%)** *(0 误识)* | 174/180 / 181/182 | ✅ PASS |
| 商店空槽 `shop_empty` | — | 70/71 (98.59%) | 70/71 (98.59%) | **71/71 (100.0%)** | 43/43 / 28/28 | ✅ PASS |
| 商店遮挡 `shop_occluded` | ~0% FP | 67/67 (0% FP) | 67/67 (0% FP) | **67/67 (0.00% FP)** | 27/27 / 40/40 | ✅ PASS |
| 严口径五槽全对 `shop_all5_strict_visible` | ≥90% | 82/86 (95.35%) | 82/86 (95.35%) | **83/86 (96.51%)** *(excl=14)* | 42/44 / 41/42 | ✅ PASS |
| 离线单帧延迟 P95（无缓存） | ≤500ms | 466.21ms | 447.77ms | **428.64ms** *(read+infer 457.91ms)* | — | ✅ PASS |

---

## 3. 原速 1x 4.0Hz 连续压力测试（Dirty-ROI 开启）

| 压力片段 | 丢帧 / 处理帧 | `read` P95 | `queue` P95 | `infer` P95 | **`state_ready_e2e` P50 / P95 / P99** | 超时帧 (>500ms) | 事件级延迟 P95 与异常 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`qitu_1` 548–616s (68s)** (`v3` 基线 → `v3.1`) | 10→**0** / 256 | 31.51ms | 442.5→**33.82ms** | 389.2→**284.99ms** | 490.6/799.7 → **121.2 / 328.3 / 469.0ms** | 119→**1/256** | `hp` 169ms (3/3)、`buy` 364ms (16/17)、`level_up` 368ms (1/1)；❌ **`refresh` P95 = 717.8ms** (5/15 >500ms) |
| **全新 `tmeng_1` 1960–2020s (60s)** (`v3.1`) | **1** / 225 | 31.34ms | 51.90ms | 265.43ms | **90.6 / 354.2 / 672.1ms** *(max 974.3ms)* | **5/225 (2.2%)** | ❌ 红队取证发现 `t=1969.33s` 假 **`hp 64→1→64`** 与 `t=1986.13s` 假 **`gold 68→1→7→68`** |

> 计时止点仍为 `backend_state_ready`（不含前端浏览器/Mac 绘制与 Windows 11 实机抓屏）；1080P 原画与跨平台 UI 仍为待验。

---

## 4. 独立冷启动红队审查发现的 4 项核心阻塞缺陷（Phase 1.2.1 准出条件）

独立冷启动红队审查子代理（只读沙箱，零共享开发上下文）经源码审阅与逐帧内存回放取证，给出了 **`REJECT`** 裁决并精确定位了以下 4 项必须先于 P1 修复的工程缺陷：

1. **【阻塞 #1】右侧面板三态分类缺陷（导致 `落希loki` HP 仅 45/50 = 90%）**：
   - **海克斯半暗弹窗误触伤害面板门限**：`_is_damage_meter_open()`（`p0_recognizer.py:473-488`）的 `std_val < 22.5` 在海克斯半暗界面（`xianggu_1_s00` `std=21.57`、`s25` `std=22.28`）误判为伤害面板打开并锁死 R0，导致 2 帧拒识。
   - **伤害面板漏检 + 逗号伤害数字误读 + 置顶偏移**：9 人口亮色伤害条将 `std` 推高至 `28.92 > 22.5`（`s37_t0778`），回退 8 行评分后把伤害 **`2,634`** 截读成 `2,63` 并提取出 **`63`**（与 `shendu s23` 同源）；`s04_t0097` 中伤害面板置顶血量纵向略偏下导致 `dm_r0` 裁偏。
   - **英雄详情面板误报**：`s13_t0283` 右键 `凯隐` 详情面板金框越过 `top_struct >= 0.14`，幻觉输出 `hp = 7`。
2. **【阻塞 #2】Dirty-ROI 缓存结构性击穿 `CausalGameStateTracker(confirm_frames=2)`（最关键架构发现）**：
   - 红队回放 `tmeng_1` 第 `59072..59128` 帧证实：`t=1969.067s` 单帧 HP OCR 误读 `64→1` 时，因果状态机正确拦截并缓冲了第 1 帧，但 `P0Recognizer` 将 `hp=1`（`status=OBSERVED`）写入了 Dirty-ROI 缓存；紧接着下一帧 `t=1969.333s` 缓存命中（`hp_ms=0.79ms`）**原地重放了同一笔未确认的 `hp=1`**，骗过 `confirm_frames=2` 直接输出了致命假掉血 **`hp 64→1 (-63)`**！
   - 此外，`not scene_valid` 时未清空缓存，且 `source_id=""` 会绕过跨视频缓存重置。
3. **【阻塞 #3】非商店过渡帧穿透底部 HUD 门控（引发 `974ms` 尖峰与假金币跳变 `68→1→7→68`）**：
   - `tmeng_1 t=1980.8s / 1986.1–1986.7s` 非商店过渡帧误过 `_detect_bottom_hud_state()`，触发 5 槽全量 3 轮回退 OCR（单帧 `584–612ms`），导致队列瞬间堆积至 `974.3ms`、丢帧 1 帧，并让 `_recognize_gold()` 幻觉出 `gold=1/7`（`CausalGameStateTracker._update_gold()` 缺少异常跳变守卫）。
   - 反方向上，`tmeng_1_s01_t0096` 阵容规划器半暗遮罩使左侧按钮 `top_half_std=10.99 < 12.0` 误判 `shop_vis=False`，单独贡献了 100 帧盲测中 5/7 的商店拒识。
4. **【阻塞 #4】采样节拍舍入与可复现审计闭环**：
   - [`realtime_bench.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/eval/realtime_bench.py) 第 73 行 `round(7.5) == 8`（Python 银行家舍入）导致 `4.0Hz` 实际按 `3.75Hz (266.7ms/帧)` 采样，加剧 `qitu` 刷新事件延迟 P95（`717.8ms > 500ms`）。
   - 需将 `enable_dirty_roi_cache=True` 正式纳入 [`scripts/run_realtime_stress_bench.py`](file:///home/antigravity/tft-livecoach/scripts/run_realtime_stress_bench.py)，在最终冻结版本上统一重跑全套回归（所有 JSON 写入 `recognizer_sha256`），并为 `tmeng_1` 60 秒压力片段补齐真值事件得分。

---

## 5. 产物索引与可复现状态

- 全新盲测真值与三版本结果：[`test_holdout_v31_new2.json`](file:///home/antigravity/tft-livecoach/data/annotations/test_holdout_v31_new2.json)、[`eval_holdout_v31_new2_v23.json`](file:///home/antigravity/tft-livecoach/data/exports/eval_holdout_v31_new2_v23.json)、[`eval_holdout_v31_new2_v3.json`](file:///home/antigravity/tft-livecoach/data/exports/eval_holdout_v31_new2_v3.json)、[`eval_holdout_v31_new2_v31_frozen.json`](file:///home/antigravity/tft-livecoach/data/exports/eval_holdout_v31_new2_v31_frozen.json)
- 原速 1x 4.0Hz 压力日志：[`realtime_stress_v31_qitu_548_616_4hz.json`](file:///home/antigravity/tft-livecoach/data/exports/realtime_stress_v31_qitu_548_616_4hz.json)、[`realtime_stress_v31_qitu_548_616_4hz_scores.json`](file:///home/antigravity/tft-livecoach/data/exports/realtime_stress_v31_qitu_548_616_4hz_scores.json)、[`realtime_stress_v31_tmeng_1960_2020_4hz.json`](file:///home/antigravity/tft-livecoach/data/exports/realtime_stress_v31_tmeng_1960_2020_4hz.json)
- 单元测试：[`tests/test_causal_replay.py`](file:///home/antigravity/tft-livecoach/tests/test_causal_replay.py) 等 10/10 PASSED。
- 下一步建议：**立刻执行小范围 Phase 1.2.1** 逐项关闭上述 4 项红队阻塞缺陷，再由冷启动红队复验通过后正式进入 P1（羁绊/装备/强化符文）。
