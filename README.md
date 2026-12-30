# insta360-face-music

一个运行在 macOS 上的实时人脸识别程序：只有识别到指定的人，才通过 Apple Music 播放音乐。当前分支默认使用 Mac 内置摄像头，不需要连接 Insta360 X5。

## 功能

- 通过 PyAV / AVFoundation 采集内置摄像头，默认 `1280×720 @ 30 fps`，预览与推理在独立线程运行。
- 使用通过 `uv add insightface` 安装的 InsightFace 2.2 Python 发布包，不从源码编译。
- 使用 `buffalo_l` 的检测和识别模型，从单张目标照片提取 512 维人脸特征，再与实时画面中的人脸做余弦相似度比较。
- 识别在独立线程按最新画面运行，默认每秒最多分析 5 帧，不阻塞摄像头预览。
- 画面中叠加人脸框：绿色表示达到门槛的目标，蓝色表示未匹配的人脸；相似度是特征距离指标，不是概率。
- 只有目标人脸连续匹配成功后才播放音乐；其他人的脸、身体、背影和 YOLO 的 `person` 检测都不会触发播放。
- 每次确认目标进入时，从 Apple Music 歌单随机挑一首歌播放；目标离开画面超过宽限时间后暂停，再次进入会重新随机选曲。

人脸图片只在本机处理，程序不上传照片或画面，也不会把人脸特征写入仓库。`.gitignore` 已排除 `references/`、`embeddings/`、模型权重和抓拍目录。

## 安装与运行

需要 macOS、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
uv run insta360-preview --no-detect
```

默认识别目标 `shaofeng`，默认参考照片是 `references/shaofeng.jpg`。该照片由本机摄像头采集，程序启动时会自动登记；参考照片目录已被 Git 忽略，不会提交到仓库。更换目标时使用 `--reference /path/to/target.jpg --target-name 名字`，参考照片必须是程序可读的 JPG、PNG 等格式，建议正脸、光线均匀、照片中只有目标一人。`--no-detect` 表示只运行摄像头预览和 InsightFace 人脸识别，不加载 YOLO。

首次加载 `buffalo_l` 时，InsightFace 会把官方模型下载到 `~/.insightface/models/buffalo_l/`，约 326 MB；之后直接复用本地模型。首次采集时 macOS 会询问摄像头权限，需要允许终端或启动程序的宿主访问摄像头。

默认歌单是“谢霆锋 - Viva”。每次确认目标进入时，程序会从该歌单中启用状态的曲目里随机挑一首，并使用 Apple Music 的单曲播放一次模式，播完不会自动接着播放歌单的下一首。需要 Mac 已登录可播放该歌单的 Apple Music 账号。首次触发时 macOS 可能询问控制“音乐”的自动化权限，需要允许。

快捷键：`F`、`F11` 或双击画面切换全屏，`Esc` 退出全屏，`Q` 退出程序。

## 识别与播放规则

1. 启动时读取参考照片，默认是 `references/shaofeng.jpg`。照片必须恰好检测到一张可用人脸，否则会明确报错，避免从合照中误登记其他人。
2. 实时画面中的每张脸与参考特征计算余弦相似度。默认门槛为 `0.45`；小于 `48` 像素的人脸不参与身份判断。
3. 连续 `3` 个新的识别批次达到门槛后才确认目标出现，并从指定歌单随机播放一首歌。
4. 目标持续出现时更新“最后看到”的时间；超过 `1.5` 秒没有新的目标匹配才判定离开并暂停。
5. 每次进入最多播放一首随机曲目。只要目标一直留在画面里，歌曲自然播放完后不会切歌或重播；目标离开后再次进入才会重新随机选一首。
6. 程序只暂停自己启动且仍在播放的目标曲目，不会暂停用户手动切换的其他音乐。

这些默认值适合作为起点。实际效果受照片质量、光线、人脸大小、角度和遮挡影响，不能把相似度门槛理解为准确率。可以通过参数调整并观察画面叠框和底部状态栏。

## 默认配置

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| 摄像头 | `MacBook Pro` | 匹配 AVFoundation 设备描述中的文字；本机解析到内置摄像头 |
| 目标名字 | `shaofeng` | 显示在人脸框和识别状态中，可用 `--target-name` 修改 |
| 参考照片 | `references/shaofeng.jpg` | 默认从本机采集，可用 `--reference` 修改 |
| 采集格式 | `1280×720 @ 30 fps` | 默认使用内置摄像头可用的 UYVY 视频格式 |
| 人脸模型 | `buffalo_l` | SCRFD-10GF 检测与 ResNet50 识别，只加载 detection 和 recognition |
| ONNX Runtime 后端 | `auto` | 优先 CoreML，其次可用后端，最后 CPU |
| 识别频率上限 | `5 fps` | 只分析最新帧，队列不会积压旧画面 |
| 相似度门槛 | `0.45` | 仅当人脸余弦相似度大于等于该值才匹配目标 |
| 最小人脸边长 | `48 px` | 原图像素；更小的人脸不参与身份比较 |
| 连续确认 | `3` 次 | 新的识别批次连续命中才确认进入 |
| 离开宽限 | `1.5 s` | 超过该时间没有目标匹配就暂停 |
| 歌单 | `谢霆锋 - Viva` | 每次确认目标进入时从启用的曲目中随机播放一首，可用 `--playlist` 修改 |

在本机 Apple Silicon Mac 上联调时，内置摄像头预览约 `30.1 fps`，CoreML 单次人脸分析约 `15–22 ms`，此时画面中检测到 1 张脸。使用官方样例构造的测试中，目标相似度约 `0.988`，另一位人物的最高相似度为 `0.071`。这些数值仅用于验证流程，实际速度与识别效果会随画面、硬件负载和参考照片变化。

## 常用参数

```bash
# 只验证识别与界面，不播放音乐
uv run insta360-preview --no-detect --no-music

# 查看内置摄像头和其他 AVFoundation 设备的索引与名称
uv run insta360-preview --list-devices

# 使用 CPU 运行 InsightFace；不启用 CoreML
uv run insta360-preview --no-detect --face-provider cpu

# 更严格的身份判断，降低误匹配机会，也可能需要目标更正面清晰
uv run insta360-preview --no-detect --similarity 0.55

# 更严格地确认进入，并缩短离开后的暂停等待
uv run insta360-preview --no-detect --confirm-hits 5 --absence-grace 0.8

# 更换随机选曲的 Apple Music 歌单
uv run insta360-preview --no-detect --playlist "另一个歌单"

# 以后重新连接 Insta360 X5 时显式指定设备和原全景采集格式
uv run insta360-preview --device "Insta360 X5" --width 2880 --height 1440 --fps 30
```

默认仍会尝试加载原来位于 `~/Projects/Archive/x5_monitor/models/yolo26x.pt` 的 YOLO 模型。人脸识别阶段不需要它时请加 `--no-detect`；需要叠加通用目标检测时可用 `--model /path/to/yolo26x.pt` 指定权重。YOLO 状态只用于显示和调试，不参与音乐触发。

## 测试

```bash
uv run python -m unittest discover -s tests -v
```

单元测试覆盖余弦相似度、目标/陌生人/小脸判断，以及音乐状态机的防误触发、离开暂停和再次进入。模型下载和真实摄像头联调需要在本机进行。

## 结构

- `src/insta360_preview/capture.py`：AVFoundation 摄像头采集、最新帧共享和自动重连。
- `src/insta360_preview/recognition.py`：InsightFace 发布包加载、参考照片登记、目标特征比较和识别状态。
- `src/insta360_preview/music.py`：目标进入确认、离开宽限、从歌单随机选曲、Apple Music 单曲播放和暂停。
- `src/insta360_preview/detection.py`：可选 YOLO26x 通用目标检测。
- `src/insta360_preview/window.py`：PySide6 预览窗口、人脸框、目标检测框和状态栏。
- `src/insta360_preview/__init__.py`：命令行参数和应用生命周期。
- `tests/`：不依赖摄像头或 Apple Music 的单元测试。

依赖由 `pyproject.toml` 和 `uv.lock` 锁定：PyAV、InsightFace、NumPy、PySide6 Essentials、ONNX Runtime、Ultralytics 等。InsightFace 的代码采用 MIT 许可证，官方预训练模型仅供非商业研究；商业使用前需要另行确认模型授权。
