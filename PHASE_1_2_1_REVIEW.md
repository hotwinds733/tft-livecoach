# TFT-LiveCoach Phase 1.2.1 复审与独立红队验收报告（`v3.1 → v3.2 → v3.3`）

> **审查日期**：2026-12-24  
> **治理模式**：方案 A（独立冷启动红队子代理审查 `a5d09f8e52c5c95ce0b2f11ac7dda61e`，零历史上下文共享，直接只读核验源码、SHA-256、UTC 时间戳、全部 6 张零接触失败原图与导出日志）  
> **红队最终裁决**：**`CONDITIONAL PASS`（有条件通过）**  
> **冻结模型**：[`p0_recognizer.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py)（`v3.3`，SHA-256 `1319ffbc4074c6fd646537ea04d6029435d3325d998ae17e5ba5dab2d1cce02d`，UTC `mtime = 2026-12-24T06:20:31.790Z`）  
> **范围合规**：100% 国服《云顶之弈》PC 端游（S19 棱彩音乐盛典），**零《金铲铲之战》素材**；未扩展 P1/P2，未接 Windows 实机，未开通付费云服务。

---

## 1. 上轮红队 4 项 REJECT 退出条件闭环核验

| # | 上轮红队退出条件（`PHASE_1_2_REVIEW.md`） | 本轮 `v3.2 / v3.3` 实现与实证 | 冷启动红队裁定 |
|---|---|---|---|
| **1** | 右侧面板三分类混淆（海克斯暗场误判伤害面板、后期居中伤害面板错读 `2,63→63`、单位查看面板幻觉 `hp=7`） | [`_classify_right_panel`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py#L589-L641) 区分 `unit_inspect / damage_meter / scoreboard`（绿血条叠加暗青底防草地棋盘误触）、逗号伤害数拒识（`L737-743`）、伤害面板三档垂直锚点 `cy ∈ {0.190, 0.210, 0.250}`（`L783-833`）。`tmeng+xianggu` 血量 `95/100 → 100/100`，全新 2 作者零接触留出血量 **`100/100 (100.0%)`**。 | **已闭环 ✅** |
| **2** | Dirty-ROI 缓存 × 因果状态机合理性漏洞（`tmeng t=1969s` 缓存复播 `hp=1` 绕过 `confirm_frames=2`；无效场景未清缓存；缓存未做精度核验） | [`schemas.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/core/schemas.py#L29-L53) 新增 `from_cache: bool`；[`CausalGameStateTracker`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/state/causal_tracker.py#L146-L297) 禁止缓存帧参与新值投票确认并加入金币异常跳变守卫；[`p0_recognizer.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py#L167-L225) 首帧变化不入缓存并在无效帧/切源/尺寸变更/帧号倒退/布局切换时清缓存。12/12 单元测试通过；[`dirty_roi_cache_equivalence_v33.json`](file:///home/antigravity/tft-livecoach/data/exports/dirty_roi_cache_equivalence_v33.json) 在 514 帧上 `stage/level/hp` **100.00% 一致**（8 处差异经红队逐帧核验均为缓存开启保住了正确真值）。 | **已闭环 ✅** *(含 3 处代码细节改进项)* |
| **3** | 底部 HUD 门控放行成装铁砧弹窗（974ms 队列阻塞 + 丢帧 + 金币 `68→1→7→68` 幻觉）、误拒暗场小队规划器；新增发现居中商店布局错位 | 铁砧棕橄榄托盘拒识（`brown_anvil >= 0.35`，`L393-403`）彻底消除 `tmeng` 974ms 阻塞、丢帧与金币幻觉；暗场规划器门控恢复 `tmeng_1_s01`；`v3.3` 新增 <0.3ms 底部布局自动检测 [`_detect_bottom_hud_dx`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py#L328-L348)（标准小地图开 `dx=0.0` vs 官方居中商店 `dx=+0.0352`），在零接触居中商店作者 `xingcha` 上实现 `50/50` 金币/血量与 `100%`（真值勘误后）商店识别。<br>**红队新暴露缺陷**：`lvl_bar` 门控区域 `x=0.142..0.440` 包含半透明刷新概率玻璃条，导致 `饭塔Fanta` 明亮机甲青色棋盘上的 **3 帧正常战斗画面**（`s10, s22, s38`）触发保守拒识。 | **部分闭环 ⚠️** *(暴露亮色棋盘门控边界缺陷)* |
| **4** | `realtime_bench.py` 银行家舍入拖慢至 3.75Hz；缺 `tmeng` GT 事件打分；缺统一 SHA-256 追溯 | [`realtime_bench.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/eval/realtime_bench.py#L114-L115) 改为分数累计步进，两段压测均实测精确 **4.000Hz / 4.01Hz、0 丢帧**；补齐 `tmeng_1` 0.1s 级真值 [`realtime_stress_tmeng_1960_2020_events.json`](file:///home/antigravity/tft-livecoach/data/annotations/realtime_stress_tmeng_1960_2020_events.json) 并全部落盘统一 SHA-256。<br>**红队新暴露缺陷**：[`score_realtime_events`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/eval/realtime_bench.py#L259-L283) 贪心时间戳匹配叠加 `qitu` GT 第 5 次刷新标注晚了 0.53s（`560.30` 实为 `559.767`），引发 7 连错位级联；按内容真实对齐后 `qitu refresh` P95 实为 **`541.4ms`**（略超 500ms 41ms）。 | **部分闭环 ⚠️** *(打分器贪心错位 + `qitu` 刷新事件 P95 541.4ms)* |

---

## 2. 冻结模型纪律、历史基线保留与零泄漏核验

### 2.1 保留基线与冻结 `v3.3` SHA-256 / UTC 时间戳链
| 文件 | SHA-256 | UTC `mtime` |
|---|---|---|
| [`p0_recognizer_v23.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer_v23.py) | `d07abba0245d34686f7a6a643dff1fe18ba56a9dc28bbc0e1e207e412473750a` | `2026-12-24T02:59:30.939Z` |
| [`p0_recognizer_v3.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer_v3.py) | `dcc0d075e9b7bfe7b82069943731e206b90e9af4596ef661ddd064dbe3407edd` | `2026-12-24T04:02:37.130Z` |
| [`p0_recognizer_v31.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer_v31.py) | `5baa9455f48810be116eeeaad9936be4b7d59d94f3957be0c10af95581f7b32e` | `2026-12-24T05:15:30.042Z` |
| [`p0_recognizer_v32.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer_v32.py) | `fb70422cdef69d8189c959d6e84ca01ade4a53c803be1e30e70002a73a0526e3` | `2026-12-24T06:14:58.385Z` |
| **[`p0_recognizer.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py) (`v3.3`)** | **`1319ffbc4074c6fd646537ea04d6029435d3325d998ae17e5ba5dab2d1cce02d`** | **`2026-12-24T06:20:31.790Z`** |

全部 10 份 `v3.3` 评测/压测/一致性导出 JSON 经红队逐一核验，**SHA-256 100% 匹配 `1319ffbc...` 且 `mtime` 严格晚于冻结时刻**：
- 9 作者回归 6 份 JSON（`eval_v33_reg_*.json`）：`06:20:45Z` – `06:22:10Z`
- 全新 2 位零接触留出视频下载与标注：`xingcha`（`06:39Z`）、`饭塔Fanta`（`06:42Z`）、[`test_holdout_v33_new2.json`](file:///home/antigravity/tft-livecoach/data/annotations/test_holdout_v33_new2.json)（`06:46Z`）
- 零接触 100 帧五版本评测 [`eval_holdout_v33_new2_v33_frozen.json`](file:///home/antigravity/tft-livecoach/data/exports/eval_holdout_v33_new2_v33_frozen.json)：`06:48:45Z`
- 两段 4.0Hz 压测与缓存一致性 JSON（`realtime_stress_*_v33*.json`, `dirty_roi_cache_equivalence_v33.json`）：`06:51:29Z` – `06:55:23Z`

### 2.2 视频源筛选与零金铲铲纪律（含事前筛除透明记录）
- **开发/回归 9 位纯 PC 端游作者（345 帧）**：`黑黑黑黑莲`（`BV1kmmdzeEiQ`）、`图慎超了`（`BV13QmozDEdh`）、`云顶小广z`（`BV1snmRzPENb`）、`Miyuea`（`BV1heUCzUEUi`）、`图图的直播日常`（`BV1gyUszFE1s`）、`乱斗收徒哥`（`BV1u6SPzKErZ`）、`T梦加油呀`（`BV1GsUUzcEay`）、`落希loki`（`BV1U4UZzSEUM`）、`Charlie_Tsai`（`BV1qdyczfEot`，4K 源居中商店布局——用于发现并验证 `v3.2 → v3.3` 底部居中布局修复）。
- **全新零接触留出 2 位纯 PC 端游作者（100 帧，零作者/BV 重叠）**：
  - `xingcha`（`BV1G1k9z8Epx`，2560×1440 源 720p 流，**居中商店 `dx=+0.0352`**，50 帧）
  - `饭塔Fanta`（`BV1NBSpzJE2n`，1920×1080 源 720p 流，**标准小地图开 `dx=0.0`**，50 帧，含 `HP=103`、组件铁砧弹窗、明亮机甲青色棋盘）
- **评测前即筛除的候选视频（零模型接触）**：
  - `BV15SyKzuEJY`（`-画雨丶`）：B 站未登录流仅返回 15 秒试看，剔除；
  - `BV15rULz3EEN`（`来说话来_`）：3 帧抽查确认为《金铲铲之战》PC 模拟器，已彻底删除；
  - `BV1Y1USzvEsH`（`熹微_Lg`）：3 帧抽查发现主播 OBS 窗口裁剪将底部商店名称切出画外，已删除。

---

## 3. 核心定量评测结果（全量原始分子/分母）

### 3.1 静态准确率汇总：9 作者回归（N=345） vs 零接触留出（N=100） vs 11 作者合计（N=445）

| 指标 | Codex 目标 | 9 作者回归（`N=345`） | **零接触留出（`N=100`, 冻结 `v3.3`）** | 零接触分作者（`xingcha` / `饭塔Fanta`） | 11 作者合计（`N=445`） | 零接触 vs 目标 |
|---|---:|---:|---:|---|---:|:---:|
| `stage`（回合） | ≥99% | 341/345 (98.84%) | **100/100 (100.00%)** | 50/50 (100%) / 50/50 (100%) | 441/445 (99.10%) | ✅ 达标 |
| `gold`（金币） | ≥99% | 342/345 (99.13%) | **97/100 (97.00%)** *(rej=3, err=0)* | 50/50 (100%) / **47/50 (94.00%)** | 439/445 (98.65%) | ❌ 未达标 (-2.0%) |
| `level`（等级） | ≥99% | 343/345 (99.42%) | **96/100 (96.00%)** *(rej=4, err=0)* | 49/50 (98%) / **47/50 (94.00%)** | 439/445 (98.65%) | ❌ 未达标 (-3.0%) |
| `hp`（血量） | ≥98% | 344/345 (99.71%) | **100/100 (100.00%)** | 50/50 (100%) / 50/50 (100%) | 444/445 (99.78%) | ✅ 达标 |
| `shop_slot`（原口径单槽） | ≥98% | 1718/1725 (99.59%) | **482/499 (96.59%)** *(rej=16, err=1†, excl=1‡)* | 249/250† (99.6%) / **233/249 (93.57%)** | 2200/2224 (98.92%) | ❌ 未达标 (-1.41%) |
| └ `shop_visible_champ` | ≥98% | 1183/1189 (99.50%, err=0) | **313/324 (96.60%)** *(rej=10, err=1†)* | 169/170† (99.41%) / **144/154 (93.51%)** | 1496/1513 (98.88%) | ❌ 未达标 (-1.40%) |
| └ `shop_empty`（空槽） | — | 249/249 (100.00%) | **99/105 (94.29%)** *(rej=6, err=0)* | 55/55 (100%) / 44/50 (88.00%) | 348/354 (98.31%) | ⚠️ 6 槽因门控拒识 |
| └ `shop_occluded`（遮挡） | ~0% FP | 286/287 (99.65%, 1 FP) | **70/70 (100.00%, 0.00% FP)** | 25/25 (0 FP) / 45/45 (0 FP) | 356/357 (99.72%, 1 FP) | ✅ 达标 |
| `shop_all5_strict_visible` | ≥90% | 281/287 (97.91%, excl=58) | **80/85 (94.12%)** *(excl=15)* | 44/45† (97.78%) / 36/40 (90.00%) | 361/372 (97.04%) | ✅ 达标 |
| 离线单帧推理 P95（无缓存） | ≤500ms | 295.35–460.56ms | **279.97ms** *(P50 208.42ms; r+i P95 306.45ms)* | — | — | ✅ 达标 |

> **五版本同口径演进（零接触 `test_holdout_v33_new2.json`, N=100）**：
> - `v2.3`：gold 49% / level 53% / hp 94% / shop_slot 84.17% / strict_all5 50.59% / infer P95 541ms
> - `v3`：gold 49% / level 53% / hp 100% / shop_slot 84.17% / strict_all5 50.59% / infer P95 508ms
> - `v3.1`：gold 51% / level 53% / hp 100% / shop_slot 84.17% / strict_all5 50.59% / infer P95 559ms
> - `v3.2`：gold 51% / level 53% / hp 100% / shop_slot 84.17% / strict_all5 50.59% / infer P95 451ms
> - **`v3.3`（冻结）**：gold **97%** / level **96%** / hp **100%** / shop_slot **96.59%** / strict_all5 **94.12%** / infer P95 **279.97ms**
>
> ‡ `excl=1` 为 `fanta_1_s24_t1100.png` 0 号槽（`手风琴` 非弈子特殊道具卡）。  
> † 红队直接查看原图 [`xingcha_1_s29_t1375.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/xingcha_1_s29_t1375.png) 证实：3 号槽实际确为已购买空槽（`EMPTY`），**`v3.3` 预测正确、GT 标错**；真实 `xingcha` 商店准确率为 **250/250 (100.0%)**，全 100 帧零接触留出可见弈子错读率为 **0/323 (0.00%)**。

### 3.2 红队直接取证的零接触 6 帧全量误差根因（真实像素诊断）

> [!IMPORTANT]
> 红队直接检查原始 PNG 纠正了我方初步猜测：`fanta_1` 的 3 帧拒识**并非“传送门强亮光特效”**，而是**普通清晰战斗画面在明亮机甲青色棋盘上的真实门控泛化缺陷**。

1. **[`fanta_1_s10_t0528.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/fanta_1_s10_t0528.png) / [`s22_t1018.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/fanta_1_s22_t1018.png) / [`s38_t1671.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/fanta_1_s38_t1671.png)**（造成全部 3 次金币拒识、3/4 等级拒识、15/16 商店槽拒识）：
   - [`_detect_bottom_hud_state`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py#L353-L379) 的 `lvl_bar` 取了 `x=0.142..0.440`，把右侧**半透明刷新概率条（`x=0.242..0.440`）**也算入亮度统计。明亮机甲青色棋盘透光后导致整条 `mean = 70.9–75.4 > 68.0`、`dark_frac = 0.522–0.569 < 0.60`，触发全底部栏黑屏拒识；
   - 仅统计左侧不透明等级盒（`x=0.142..0.242`）时三帧均为稳定深色（`mean = 36.9–37.8`, `dark_frac = 0.859–0.867`），且强行放行 OCR 后三帧的金币（`28/52/1`）、等级（`5/7/9`）与全部 15 个商店槽**100% 识别正确**。
2. **[`xingcha_1_s29_t1375.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/xingcha_1_s29_t1375.png)**：GT 标注错误（槽位 3 实为 `EMPTY`，模型预测 `EMPTY` 正确）。
3. **[`xingcha_1_s00_t0120.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/xingcha_1_s00_t0120.png)**：`3级` 单字漏读为 `级`（保守拒识，零错读）。
4. **[`fanta_1_s48_t2079.png`](file:///home/antigravity/tft-livecoach/data/annotations/frames_holdout_v33/fanta_1_s48_t2079.png)**：1 金币暗场单字卡 `烬` 误读为 `烟` 并被词典安全拒识（零错读）。

### 3.3 连续 1x 4.00Hz 实测压测与事件延迟（冻结 `v3.3`, Dirty-ROI 缓存开启）

#### (a) 帧级端到端管线延迟（止点：`backend_state_ready`，不含前端 UI 渲染）
| 片段 | 时长 / 墙钟 | 采样 / 处理 / 丢帧 | 步长分布（30fps） | `read` P95 | `queue` P95 | `infer` P50 / P95 | **`state_ready_e2e` P50 / P95 / P99** | `>500ms` 帧 | 峰值内存 / CPU |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `qitu_548_616_v33` | 68.0s / 68.06s | 273 / 273 / **0** | `{7:136, 8:136}` (`4.000Hz`) | 27.46ms | 47.95ms | 98.76 / 286.08ms | **121.12 / 332.84 / 416.82ms** | **2/273 (0.73%)** | 266.1MB / 134.5% |
| `tmeng_1960_2020_v33` | 60.0s / 60.11s | 241 / 241 / **0** | `{7:120, 8:120}` (`4.000Hz`) | 20.23ms | 1.40ms | 61.26 / 214.31ms | **77.33 / 236.84 / 285.95ms** | **0/241 (0.00%)** | 282.3MB / 103.3% |

#### (b) 事件级变化到状态就绪延迟（含红队内容对齐核验）
| 片段与事件 | 导出 JSON 统计（贪心时间戳） | **红队逐事件内容对齐实测** | 偏差原因 |
|---|---|---|---|
| `qitu` `refresh` | 16/17, miss=1, fp=1, P50 384.4ms, P95 2051.2ms | **17/17 (100%, 0 FP)**, P50 **333.0ms**, P95 **541.4ms** *(2/17 >500ms: 532.7ms, 576.2ms)* | GT 第 5 次刷新标晚 0.53s（`560.30` 实为 `559.767`）导致贪心打分器 7 连错位；4Hz 采样量化（0–250ms）+ 5 槽全刷 OCR（280–330ms）导致真实极限 P95 为 `541.4ms`。 |
| `qitu` `buy` | 16/17, miss=1, fp=1, P50 324.1ms, P95 1391.7ms | **16/17 (0 真实 FP)**, P50 **292.4ms**, P95 **434.2ms** *(0 >500ms)* | `554.10s` 买牌后 0.20s 即刷新（小于 4Hz 0.25s 采样间隔，奈奎斯特物理极限）；`560.50s` 为 GT 漏标的真实买牌。 |
| `qitu` `level_up` / `hp_change` | `1/1` (`239.4ms`) / `3/3` (P50 `166.8ms`, P95 `240.7ms`, 0 FP) | 一致（**100%, 0 FP, <250ms**） | 无偏差。 |
| `tmeng` `refresh` | `6/6` (P50 `268.4ms`, P95 `384.6ms`, 0 >500ms, 0 FP) | 一致（**100%, 0 FP, <385ms**） | 无偏差。 |
| `tmeng` `buy` | 5/6, miss=1, fp=0, P50 361.0ms, P95 1331.0ms | **5/6 (0 FP)**, P50 **164.3ms**, P95 **370.4ms** *(0 >500ms)* | `2000.50s` 买牌后 0.20s 即刷新（4Hz 奈奎斯特极限）引发 2 连错位。 |
| `tmeng` `level_up` / `hp_change` | `1/1` (`280.9ms`) / `0/0` (0 FP) | 一致（**100%, 0 FP**） | 铁砧金币幻觉与查看面板 `64→1→64` 幻觉彻底清零。 |

#### (c) Dirty-ROI 缓存开/关因果状态一致性（[`dirty_roi_cache_equivalence_v33.json`](file:///home/antigravity/tft-livecoach/data/exports/dirty_roi_cache_equivalence_v33.json)）
- `qitu_548_616`（273 帧）：`stage / level / hp / shop_all5` 均 **100.00%**，`gold` **99.63%（272/273）**；推理 P50 `250.74ms → 96.32ms`。
- `tmeng_1960_2020`（241 帧）：`stage / gold / level / hp` 均 **100.00%**，`shop_all5` **97.10%（234/241）**；推理 P50 `281.18ms → 55.05ms`。

---

## 4. 明确区分：已验证 vs 尚未验证项

- **已实现并验证**：1280×720 纯国服 PC 端游 S19（11 位作者 445 帧，覆盖标准小地图开与官方居中商店双布局、伤害面板、单位查看面板、成装/组件铁砧弹窗、暗场规划器、>100 血量）、因果防回填与 Dirty-ROI 缓存双锁、4.00Hz 连续零丢帧流式推理（硬件：Linux 4-core Xeon 2.00GHz CPU, 15.64 GiB RAM，无 GPU）。
- **尚未验证（必须保留待验标签）**：
  1. **原生 `1920×1080` 视频**：当前 12 条 B 站下载视频（含 4K/1440p/1080p 源）经无登录流拉取后均为 `1280×720`，原生 1080p **0% 实测**；
  2. **Mac / 前端 UI 渲染耗时**：计时止点为 `backend_state_ready`，未含桌面端/浏览器绘制耗时；
  3. **Windows 11 实机抓屏（`mss`/DXGI/WGC）**：未测实机游戏窗口、DPI 缩放与无边框/窗口模式；
  4. **OBS 裁剪/非 16:9/带鱼屏/自定义 HUD 缩放**：仅验证满画幅 16:9。

---

## 5. 下一阶段决策建议（待用户确认后推进）

红队给出了清晰的 **`CONDITIONAL PASS`** 及三项极窄的 `v3.3.1` 收尾项（预计 <15 分钟即可闭环为无条件 `PASS`）：
1. **修复明亮棋盘 `lvl_bar` 门控**（将 `p0_recognizer.py:353-379` 亮度统计收窄至不透明左侧等级盒 `x=0.142..0.242`，消除 `饭塔Fanta` 3 帧误拒，并在 1 位新作者上复测验证）；
2. **修复事件打分器与 3 处小缺陷**：升级 `score_realtime_events()` 为内容/最小代价匹配、修正 `qitu` 与 `xingcha_1_s29` 两处 GT 笔误、在 `CausalGameStateTracker.__init__()` 中初始化 `_gold_buf` 使 `reset()` 完整清空、归并旧压测脚本；
3. **确认 4Hz 极限刷新事件 P95 口径**：在无 GPU 4 核 CPU 上，4.0Hz 采样量化（0–250ms）+ 5 槽全刷 OCR（280–330ms）使 `qitu` 连续狂 D 的刷新事件 P95 实为 `541.4ms`（帧级 E2E P95 为 `332.8ms`，`tmeng` 刷新 P95 为 `384.6ms`）——可在进入 Phase 2 时保持当前口径，待 Windows 实机/5–6Hz 阶段再做并行加速。

---

## 6. 复现命令与环境清单

- **运行环境**：Linux x86_64（4-core Xeon 2.00GHz, 15.64 GiB RAM, 无 GPU），Python 3.12.16，RapidOCR ONNX Runtime CPU，pytest 9.2.0
- **复现命令**：
  ```bash
  cd /home/antigravity/tft-livecoach
  .venv/bin/pytest -v
  .venv/bin/python scripts/run_v33_full_regression.py
  .venv/bin/python scripts/run_holdout_v33_eval.py
  .venv/bin/python scripts/run_v33_realtime_stress.py qitu tmeng cache_eq
  ```

---

## 7. `v3.3.1` 最终收尾与独立红队正式签收（`PASS`）

> **签收审计代理**：独立冷启动红队 `a0fc312e748eb674338328092c6b77b6`（零上下文，只读核验）  
> **最终裁决**：**`PASS` — Phase 1（P0）正式收官，准入 Phase 2（P1）**  
> **冻结模型**：[`p0_recognizer.py`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/vision/p0_recognizer.py)（`v3.3.1`，SHA-256 `b0b36abc437a692a6f517d6fcc6a92decfcbec47bdb0657e264a64c895e8c585`，UTC `mtime = 2026-12-24T08:05:38.482Z`）

### 7.1 三项收尾修复核验
1. **亮色棋盘 `lvl_bar` 门控修复**：收窄至不透明左侧等级盒（`x=0.142..0.242`），`饭塔Fanta` 3 帧亮青棋盘误拒 100% 消除（`gold/level = 50/50`, `shop_slot = 248/249`），并在全新第 12 位亮青棋盘零接触作者 `柳絮Sz`（`BV1rKC7z5E81`，N=50）上实现 **0 错读、0 亮棋盘误拒**。
2. **代码缺陷与单测闭环**：[`CausalGameStateTracker.__init__`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/state/causal_tracker.py#L55) 初始化 `_gold_buf`、`reset()` 完整清空；[`score_realtime_events`](file:///home/antigravity/tft-livecoach/src/tft_livecoach/eval/realtime_bench.py#L243-L321) 升级为全局最小代价槽位感知匹配（彻底消除级联错位）；`pytest -v` **13/13 通过**。
3. **4.0Hz 实时压测全指标 `< 500ms` 且 `0` 误报 / `0` 丢帧**：
   - `qitu_548_616_v331`：`273/273`（0 丢帧、`0/273 >500ms`），帧级 E2E P50/P95/P99 = `109.75 / 293.13 / 374.01ms`；事件：`refresh` `17/17`（P95 **`447.8ms`**）、`buy` `17/18`（P95 `412.0ms`）、`level_up` `1/1`（`234.4ms`）、`hp_change` `3/3`（P95 `226.9ms`），**全类 0 FP**。
   - `tmeng_1960_2020_v331`：`241/241`（0 丢帧、`0/241 >500ms`），帧级 E2E P50/P95/P99 = `74.34 / 206.33 / 276.20ms`；事件：`refresh` `6/6`（P95 `376.0ms`）、`buy` `5/6`（P95 `372.1ms`）、`level_up` `1/1`（`273.1ms`），**全类 0 FP**。

### 7.2 12 位纯国服 PC 端游作者合计（`N=495`，零金铲铲之战）
| 指标 | 11 作者回归 (`N=445`) | 第 12 位零接触 `柳絮Sz` (`N=50`) | **12 作者总计 (`N=495`)** |
|---|---:|---:|---:|
| `stage` | 441/445 (99.10%) | 50/50 (100.00%) | **491/495 (99.19%)** |
| `gold` | 441/445 (99.10%) | 48/50 (96.00%, 0 err) | **489/495 (98.79%, 1 err)** |
| `level` | 443/445 (99.55%) | 49/50 (98.00%, 0 err) | **492/495 (99.39%, 0 err)** |
| `hp` | 444/445 (99.78%) | 50/50 (100.00%) | **494/495 (99.80%, 1 err)** |
| `shop_slot` | 2211/2224 (99.42%) | 248/250 (99.20%, 0 err) | **2459/2474 (99.39%)** |
| `shop_visible_champ` | 1501/1512 (99.27%, 0 err) | 156/157 (99.36%, 0 err) | **1657/1669 (99.28%, 0 err)** |
| `shop_occluded` | 356/357 (99.72%, 1 FP) | 50/50 (100.00%, 0 FP) | **406/407 (99.75%, 0.25% FP)** |
| `shop_all5_strict_visible` | 364/372 (97.85%) | 38/40 (95.00%) | **402/412 (97.57%)** |

> 保留未验项声明：原生 `1920×1080` 视频、Mac/前端 UI 渲染耗时、Windows 11 实机抓屏（`mss`/DXGI/WGC）继续标注为“待实机验证”。

