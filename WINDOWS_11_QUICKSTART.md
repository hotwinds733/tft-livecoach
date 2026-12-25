# TFT-LiveCoach — Windows 11 国服端游 1 分钟启动指南

> **合规与安全红线**：本程序 100% 纯像素只读（仅调用 Windows 标准桌面捕获 `mss` 与只读窗口几何 API `user32`），**绝不打开游戏进程句柄、绝不读内存、绝不注入渲染层、绝不模拟键鼠操作**，仅输出纯文字决策提示（无语音播报）。

## 1. 首次安装与一键启动

1. 安装 **Python 3.11 或 3.12**（安装时勾选 `Add Python to PATH`）和 **Git**。
2. 克隆代码仓库：
   ```powershell
   git clone https://github.com/hotwinds733/tft-livecoach.git
   cd tft-livecoach
   ```
3. **直接双击 `launch_win11.bat`**（自动创建 `.venv`、安装 `win11` 依赖 `mss + pywebview`、自动拉取已训练的 P1 装备/海克斯 + P2 真实 3D 棋子 ONNX 模型、并打开独立置顶伴随窗）。

## 2. 国服游戏画面设置（推荐）

- 在国服《英雄联盟 / 云顶之弈》游戏内将显示模式设为 **无边框（推荐，适合双屏）** 或 **窗口模式（推荐 `1920×1080` 或 `1600×900`，伴随窗贴放右侧）**。
- 程序自动开启 Windows Per-Monitor-V2 DPI 感知（支持 100% / 125% / 150% 缩放不偏移）并自动适配 `16:9` 比例。

## 3. 可选：启用千问 / DeepSeek 关键回合战略复盘

- **不配置任何 API Key 也能 100% 离线免费运行**（本地 `<250ms` 完整视觉识别 + 经济/合装/海克斯/Top 3 阵容路线/侦察站位 + 本地战略文字建议）。
- 如需在 `2-1 / 3-2 / 4-2 / 5-1` 或按 **`G` 键**时调用云端大模型（内置 `25s` 冷却 + 单局上限 `12` 次 + 自动关闭慢速思考链，约 ¥0.01～¥0.02/局），任选其一配置环境变量即可：
  - **推荐：阿里云百炼（千问，国内直连最稳，同一 Key 也可切百炼托管的 DeepSeek）**
    ```powershell
    setx DASHSCOPE_API_KEY "你的_阿里云百炼_API_Key"
    ```
    （默认调用 `qwen-plus`；如需切换更快更省的 `qwen3.8-flash` 或百炼托管的 `deepseek-v4.1-flash-1214`，再加一句 `setx LLM_MODEL "qwen3.8-flash"` 即可）
  - **或：DeepSeek 官方 API**
    ```powershell
    setx DEEPSEEK_API_KEY "你的_DeepSeek_API_Key"
    ```
    （默认调用 `deepseek-flash`，自动关闭思考链保低延迟）
- 配置完后**重新双击 `launch_win11.bat`** 即可生效（密钥只读环境变量，永不写入代码或仓库）。

## 4. 常用命令行模式

- **实机运行（置顶伴随窗）**：`tft-livecoach live --fps 2.5`
- **无游戏时用录像测试伴随窗**：`tft-livecoach live --demo-video 你的录像.mp4`
- **双屏副屏 / 指定显示器**：`tft-livecoach live --monitor 2`
- **打开 ROI 标定与逐帧调试台**：`tft-livecoach studio --port 8765`
