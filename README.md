# Insta360 X5 · YOLO26x 实时检测

一个运行在 macOS 上的实时摄像头目标检测程序：

- 通过 PyAV / AVFoundation 从 Insta360 X5 持续采集 `2880×1440 @ 30 fps` 的自动拼接全景。
- 使用 `yolo26x.pt` 进行 COCO 80 类目标检测，并在 Apple Silicon 的 **MPS** 后端以 FP16 加速。
- 在原始视频上叠加检测框、类别和置信度，底部状态栏显示实际预览帧率、推理耗时、检测帧率与目标数量。
- 检测在独立线程运行并自动跳过旧帧，模型推理较慢时不会阻塞摄像头预览。
- 检测到 `person` 后，通过 AppleScript 控制 Mac 上的 Apple Music 播放曲库或歌单中的《最最美好的夏天》；人离开后自动暂停。

## 运行

需要 macOS 和已安装的 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
uv run insta360-preview
```

默认模型位于 `/Users/shaonfeng/Projects/Archive/x5_monitor/models/yolo26x.pt`。也可以用 `--model` 指向其他权重。首次运行若系统询问摄像头权限，请选择允许；首次检测到人、程序需要控制 Apple Music 时，macOS 可能询问自动化权限，请选择允许。

快捷键：

- `F`、`F11` 或双击画面：进入或退出全屏。
- `Esc`：退出全屏。
- `Q`：退出程序。

## 默认检测配置

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| 模型 | `yolo26x.pt` | Ultralytics YOLO26x，COCO 80 类 |
| 推理设备 | `auto` → `mps` | 自动选择 Apple Metal GPU；本机实测可用 |
| 推理精度 | `FP16` | MPS 上通过 `quantize=16` 启用 |
| 模型输入尺寸 | `640` | 原始 2880×1440 帧由 Ultralytics 缩放后推理，检测框映射回原始画面 |
| 置信度阈值 | `0.25` | 调高可减少低置信度框 |

在 Apple M4（10 核 GPU）上的一次集成实测：原始预览约 `30.2 fps`，YOLO26x 平均推理约 `42 ms`，检测约 `23.9 fps`，同时检测到 4 个目标。实际数值随画面内容、尺寸和系统负载变化。

## 人员检测触发 Apple Music

- 连续两个检测批次出现置信度不低于 `0.35` 的 `person` 后开始播放，降低单帧误检导致的误触发。
- 默认曲目为《最最美好的夏天》。程序会在 Apple Music 的本地曲库和用户歌单中按完整曲名查找，通过 Apple Music 订阅播放；需要 Mac 已登录对应 Apple ID 且曲目可播放。本机该曲目位于用户歌单“谢霆锋 - Viva”，艺人显示为“天才小格格格”。
- 每次人员进入只播放一遍目标曲目，使用 Apple Music 的单曲播放一次模式，结束后不会顺带播放歌单里的下一首。只要人仍在，本次进入不会重新触发；全部离开后再次有人进入，才会再次播放。
- 离开判定需要连续 `0.6` 秒没有检测到置信度不低于 `0.25` 的 `person`。若目标曲目仍在播放，程序会暂停它；这个宽限可避免 YOLO 漏检一帧就中断播放。
- 程序只暂停由它启动且仍在播放的目标曲目，不会暂停用户手动切换到的其他曲目。退出程序时也会尝试暂停尚未结束的目标曲目。
- 播放期间，窗口底部状态栏显示“正在播放《最最美好的夏天》”；找不到曲目、未授权自动化或 Apple Music 无法播放时显示“Apple Music 不可用”，并在后台重试。

如果状态栏提示 Apple Music 不可用，请确认目标曲目已添加到“音乐”App 的曲库或任一用户歌单、Apple Music 可正常播放该曲目，并在“系统设置 → 隐私与安全性 → 自动化”中允许运行本程序的终端控制“音乐”。

## 常用参数

```bash
# 明确要求使用 MPS；若 MPS 不可用则显示检测错误
uv run insta360-preview --accelerator mps

# 提高模型输入尺寸；细节更好，但推理更慢
uv run insta360-preview --imgsz 960

# 只保留置信度较高的结果
uv run insta360-preview --conf 0.5

# 使用 MPS FP32（较慢，便于比较精度或排查 FP16 问题）
uv run insta360-preview --accelerator mps --fp32

# 换模型或临时关闭检测
uv run insta360-preview --model /path/to/model.pt
uv run insta360-preview --no-detect

# 更换检测到人时播放的曲目，或临时关闭 Apple Music 播放
uv run insta360-preview --track "最最美好的夏天"
uv run insta360-preview --no-music

# 查看摄像头名称与索引
uv run insta360-preview --list-devices
```

## 结构

- `src/insta360_preview/capture.py`：摄像头采集、UYVY → BGR 转换、最新帧共享，以及断开后的自动重连。
- `src/insta360_preview/detection.py`：独立 YOLO 推理线程、MPS/FP16 选择、结果归一化和检测统计。
- `src/insta360_preview/music.py`：人员持续在场状态机、防抖、Apple Music 曲目查找、单曲播放、状态检查及离开时暂停。
- `src/insta360_preview/window.py`：PySide6 窗口、原始视频绘制、检测框叠加和状态栏。
- `src/insta360_preview/__init__.py`：命令行参数与应用生命周期。

依赖由 `pyproject.toml` 和 `uv.lock` 锁定，包括 PyAV、NumPy、PySide6 Essentials、Ultralytics、PyTorch 及其依赖。
