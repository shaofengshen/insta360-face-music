# insta360-face-music

一个运行在 macOS 上的实时人脸识别程序：通过摄像头确认指定的人是否出现在画面中，并只在本人出现时控制 Apple Music 播放音乐。

当前版本以**人脸识别**为主：默认使用 Mac 内置摄像头，不连接 Insta360 X5，也不需要加载 YOLO。项目里仍保留可选的 YOLO 通用目标检测，仅用于画面叠框和调试，详细说明见[可选的 YOLO 通用检测](#可选的-yolo-通用检测)。

## 功能

- 通过 PyAV 的 AVFoundation 后端采集摄像头，默认请求 `1280×720 @ 30 fps`；采集、预览和人脸推理在独立线程运行，摄像头断开后会自动重连。
- 使用 InsightFace 的 `buffalo_l` 模型检测人脸并提取 512 维特征，只加载 `detection` 和 `recognition` 两个模块。
- 启动时从一张参考照片登记目标人物；之后把实时画面中的每张脸与参考特征做余弦相似度比较。
- 识别线程只处理最新画面，默认每秒最多分析 5 帧，推理变慢或预览卡顿时不会积压旧帧。
- 画面实时叠加人脸框：绿色表示达到门槛的目标，蓝色表示未匹配或过小的人脸，并显示目标名字、相似度或“人脸过小”。
- 只有目标人脸连续匹配成功后才播放音乐。其他人的脸、身体、背影，以及 YOLO 检出的 `person`，都不会触发播放。
- 每次确认目标进入时，从指定 Apple Music 歌单的启用曲目中随机播放一首；目标离开超过宽限时间后暂停，再次进入才会重新随机选曲。

人脸照片和摄像头画面只在本机处理，程序不会上传它们。模型权重、参考照片和提取出的特征都不会提交到仓库。

## 环境要求

- macOS。当前默认配置以内置摄像头和 Apple Silicon 上的 CoreML 为准，其他环境可尝试 `--face-provider cpu`。
- Python 3.12 和 [uv](https://docs.astral.sh/uv/)。`uv` 会按 `.python-version` 准备解释器。
- 已登录的 Apple Music，以及资料库中包含目标歌单、可播放该歌单曲目的账号。
- 能访问摄像头的终端或运行宿主；首次下载 `buffalo_l` 模型时需要网络。

## 快速开始

```bash
uv sync
```

准备参考照片。默认目标是 `shaofeng`，默认照片路径是 `references/shaofeng.jpg`。`references/` 已被 Git 忽略，新克隆的仓库不会自带这张照片，需要自行放到该位置，或者用 `--reference` 指定其他路径。参考照片应清晰、光线均匀、以正脸为主，并且只包含目标一人。

启动人脸识别与音乐联动：

```bash
uv run insta360-preview --no-detect
```

`--no-detect` 会跳过 YOLO。程序目前仍默认启用 YOLO 检测，未指定该参数时会要求本机存在原项目的 YOLO 权重，因此人脸识别主流程推荐始终带上它。

只想验证识别和界面、不控制音乐时运行：

```bash
uv run insta360-preview --no-detect --no-music
```

首次启动会依次遇到以下准备工作和系统权限：

1. InsightFace 会把 `buffalo_l` 官方模型下载到 `~/.insightface/models/buffalo_l/`，磁盘占用约 325 MB；之后直接复用本地缓存。程序只加载其中的检测和识别模块。
2. 首次采集画面时，macOS 会请求摄像头权限，需要允许终端或启动程序的宿主访问摄像头。未识别到摄像头时，画面会显示等待状态并持续重连。
3. Apple Music 默认歌单是“谢霆锋 - Viva”。歌单名需要与 Apple Music 用户歌单中的名称一致，且至少有一首启用曲目。需要时可用 `--playlist` 更换。
4. 首次触发播放时，macOS 可能询问是否允许当前终端或宿主控制“音乐”。请允许；如果曾拒绝，可到“系统设置 → 隐私与安全性 → 自动化”中放开对应权限。

## 界面与快捷键

识别运行后，底部状态栏会显示预览帧率、人脸推理后端与平均耗时、画面中的人脸数、可比较人脸的最高相似度，以及当前是否识别到目标。音乐播放时标题会追加正在播放的曲目；音乐控制失败时标题会提示“Apple Music 不可用”。

| 操作 | 效果 |
| --- | --- |
| 双击画面，或按 `F`、`F11` | 切换全屏与窗口 |
| `Esc` | 退出全屏 |
| `Q` 或 `Command-Q` | 退出程序；退出时会尝试暂停由程序启动且仍在播放的曲目 |

## 识别与播放规则

1. **登记目标。** 启动时读取参考照片，照片必须恰好检测到一张人脸。找不到人脸、检测到多张脸或图片无法读取时，程序不会登记目标，状态栏会显示“人脸识别不可用”及原因，避免从合照中误选其他人。
2. **判断相似度。** 每个识别批次中，边长不小于 `48 px` 的人脸与参考特征计算余弦相似度；默认达到 `0.45` 才算匹配目标。更小或特征无效的人脸不参与身份判断，也不会触发音乐。相似度只是特征距离指标，不是概率。
3. **确认进入。** 需要连续 `3` 个新的识别批次命中目标，才确认目标进入。单个孤立命中不会播放；中间出现任意一个未命中目标的批次，连续计数会清零。这里的“连续”按识别批次计算，不是摄像头原始帧数。
4. **判断离开。** 目标已确认在场时，每个继续命中目标的新批次都会刷新“最后看到”的时间。超过 `1.5` 秒没有新的目标匹配，才判定离开；短暂漏检不会立即暂停。
5. **一次进入播放一首。** 确认进入后，程序在指定歌单的启用曲目中随机选一首，并用 Apple Music 的单曲播放一次模式播放，播完不会自动接着播下一首。只要目标一直留在画面里，即使歌曲已经自然播完，或你手动暂停、切换了曲目，也不会在本轮进入内重新播放；需要离开超过宽限时间，再重新进入并完成连续确认。
6. **播放失败会重试。** 歌单不存在、没有启用曲目或暂时无法控制 Music 时，预览和识别继续运行；只要目标仍在画面内，程序会退避重试启动本轮曲目。
7. **只暂停自己的曲目。** 目标离开时，程序只会暂停自己启动、仍由它播放且曲目 ID 未变的歌；如果已经自然播完，或你已手动切到别的音乐，不会暂停你后来选择的曲目。暂停命令失败时会在目标离开期间继续重试。

这些默认值只是起点。实际识别效果受参考照片质量、光线、人脸大小、角度、遮挡和镜头差异影响；可以观察叠框颜色与状态栏相似度再调整门槛。

## 参数

### 摄像头

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--device` | `MacBook Pro` | 摄像头名称中的文字（忽略大小写）或 AVFoundation 视频设备索引，默认匹配内置摄像头 |
| `--width` | `1280` | 请求的采集宽度（像素） |
| `--height` | `720` | 请求的采集高度（像素） |
| `--fps` | `30` | 请求的采集帧率 |
| `--list-devices` | - | 列出 AVFoundation 输入设备的索引、媒体类型和名称后退出 |

采集使用 `uyvy422` 像素格式。如果摄像头实际返回的尺寸与请求不一致，程序会报告错误并重连。内置摄像头默认值适用于本机；换机器后先用 `--list-devices` 确认设备名称。

### 人脸识别与音乐

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--reference PATH` | `references/shaofeng.jpg` | 目标人物的单人参考照片；路径不存在时启动报错 |
| `--target-name NAME` | `shaofeng` | 目标名字，用于人脸框标签、状态栏和窗口标题 |
| `--face-provider` | `auto` | InsightFace 的 ONNX Runtime 后端：`auto`、`coreml` 或 `cpu` |
| `--similarity` | `0.45` | 余弦相似度门槛，范围 `(0, 1]`；越大越严格 |
| `--recognition-fps` | `5` | 每秒最多分析的帧数；实际速度还受推理耗时限制 |
| `--min-face-size` | `48` | 参与身份比较的人脸最小边长，单位为原图像素 |
| `--confirm-hits` | `3` | 确认进入所需的连续命中批次数 |
| `--absence-grace` | `1.5` | 目标最后一次匹配后，判定离开并暂停音乐前等待的秒数 |
| `--playlist` | `谢霆锋 - Viva` | 随机选曲的 Apple Music 用户歌单名 |
| `--no-music`、`--no-audio` | 关闭 | 仍识别人脸并显示叠框，但不创建音乐服务，也不控制 Apple Music |
| `--no-recognition` | 关闭 | 关闭人脸识别，只保留预览或 YOLO 调试；此模式下不会触发音乐 |

`--face-provider auto` 会由 InsightFace 2.2 按可用执行后端选择，优先 CoreML、保留 CPU 回退；`coreml` 显式请求 CoreML 并允许回退到 CPU，`cpu` 只使用 CPU。`--no-recognition` 不需要参考照片，即使没有同时传 `--no-music` 也不会播放音乐。

## 常用命令

以下命令都以人脸识别为主流程：

```bash
# 只验证人脸识别与预览，不加载 YOLO，也不控制音乐
uv run insta360-preview --no-detect --no-music

# 只查看摄像头预览，不做任何人脸识别或目标检测
uv run insta360-preview --no-detect --no-recognition

# 查看摄像头及其他 AVFoundation 输入设备的索引与名称
uv run insta360-preview --list-devices

# 更换目标人物、参考照片和随机选曲的歌单
uv run insta360-preview --no-detect --reference /path/to/target.jpg --target-name "名字" --playlist "另一个歌单"

# 使用 CPU 运行 InsightFace，不启用 CoreML
uv run insta360-preview --no-detect --face-provider cpu

# 更严格的身份判断，降低误匹配机会，也可能需要目标更正脸、清晰
uv run insta360-preview --no-detect --similarity 0.55

# 更严格地确认进入，并缩短离开后的暂停等待
uv run insta360-preview --no-detect --confirm-hits 5 --absence-grace 0.8

# 需要更快响应时提高分析频率上限，同时适当收紧确认次数
uv run insta360-preview --no-detect --recognition-fps 8 --confirm-hits 4

# 以后重新连接 Insta360 X5 时显式指定设备与原全景采集尺寸
uv run insta360-preview --no-detect --device "Insta360 X5" --width 2880 --height 1440 --fps 30
```

## 可选的 YOLO 通用检测

YOLO26x 检测在原相机预览项目中就已存在，和当前的人脸识别是两条独立链路：它只输出通用目标类别、置信度和框，用于叠框和状态栏调试，**不参与身份判断，也不会触发或暂停音乐**。主流程不需要它。

需要注意，命令行为了兼容原用法，仍把 YOLO 设为默认开启：不传 `--no-detect` 时，启动阶段会先检查权重文件，默认路径不存在就直接报错退出；文件存在则加载 YOLO 并与人脸识别并行运行。因此只用当前主要功能时请加 `--no-detect`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--no-detect` | YOLO 默认开启 | 不加载 YOLO 权重，推荐用于人脸识别主流程 |
| `--model PATH` | `~/Projects/Archive/x5_monitor/models/yolo26x.pt` | YOLO 权重路径，仅在不加 `--no-detect` 时检查和使用 |
| `--imgsz` | `640` | YOLO 模型输入尺寸 |
| `--conf` | `0.25` | YOLO 检测置信度门槛，范围 `(0, 1]` |
| `--accelerator` | `auto` | YOLO 的 PyTorch 推理设备：`auto` 优先 MPS，不可用时回退 CPU；也可显式指定 `mps` 或 `cpu` |
| `--fp32` | 关闭 | 让 YOLO 在 MPS 上使用 FP32；默认在 MPS 上量化到 FP16，CPU 始终为 FP32 |

`--face-provider` 只影响人脸识别的 ONNX Runtime，`--accelerator` 只影响 YOLO 的 PyTorch，两者互不依赖。

```bash
# 在本地已有兼容权重时，同时运行人脸识别与 YOLO 叠框
uv run insta360-preview --model /path/to/yolo26x.pt

# 只调试 YOLO 通用检测，不做人脸识别，也不需要参考照片
uv run insta360-preview --no-recognition --model /path/to/yolo26x.pt
```

## 故障排查

| 现象 | 处理方向 |
| --- | --- |
| 启动提示目标参考照片不存在 | 把照片放到 `references/shaofeng.jpg`，或用 `--reference` 指向实际文件 |
| 启动提示模型文件不存在 | 人脸识别主流程应加 `--no-detect`；只有需要 YOLO 时才传 `--model` |
| 状态栏提示“人脸识别不可用” | 查看标题后面的原因，常见原因是参考照片找不到脸、出现多张脸或无法读取 |
| 一直显示等待摄像头或画面中断重连 | 用 `--list-devices` 查设备名称，确认相机权限、设备占用和请求的分辨率/帧率受支持 |
| 首次启动停在正在加载人脸识别模型 | 首次需要下载 `buffalo_l`，确认网络可达 `~/.insightface/models/buffalo_l/` 已出现所需文件 |
| 标题提示“Apple Music 不可用” | 确认已登录 Music、歌单名完全一致且位于用户歌单、歌单有启用曲目，并检查自动化权限 |
| 画面有蓝色人脸框但目标不触发 | 查看标签是“人脸过小”还是相似度低于门槛；让目标更靠近、正脸、光线更均匀，或结合实际样本调整参数 |
| 目标一直在画面里，却只播完一首就停 | 这是预期行为；每轮进入最多一首，需要离开超过 `--absence-grace` 后重新进入才会再随机选曲 |

## 测试

```bash
uv run python -m unittest discover -s tests -v
```

当前 9 个单元测试不依赖真实摄像头、已下载模型或 Apple Music。识别测试覆盖余弦相似度计算、目标与陌生人区分、过小或无效人脸不会触发，以及默认目标名和参考照片路径；音乐测试通过假后端验证未匹配不播放、单次命中不确认、确认后每次进入只播放一首、在场时不误暂停、离开后暂停，以及再次进入重新选曲。

真实摄像头采集、`buffalo_l` 下载与推理速度、AppleScript 控制 Apple Music 仍需在本机联调；实际性能以状态栏显示为准。

## 项目结构

- `src/insta360_preview/__init__.py`：命令行参数解析、初始化各服务与 Qt 应用生命周期。
- `src/insta360_preview/capture.py`：AVFoundation 摄像头采集、最新帧共享、帧率统计和自动重连。
- `src/insta360_preview/recognition.py`：InsightFace 加载、参考照片登记、余弦相似度比较与识别状态发布。
- `src/insta360_preview/music.py`：进入确认、离开宽限、Apple Music 歌单随机选曲、单曲播放、播放状态跟踪和暂停重试。
- `src/insta360_preview/window.py`：PySide6 预览窗口、人脸框、可选 YOLO 框、状态栏和快捷键。
- `src/insta360_preview/detection.py`：可选 YOLO26x 通用目标检测，仅用于调试展示。
- `tests/`：不依赖摄像头、模型文件或 Apple Music 的单元测试。

依赖由 `pyproject.toml` 和 `uv.lock` 锁定，主要包括 PyAV、InsightFace 2.2、NumPy、PySide6 Essentials、ONNX Runtime 和 Ultralytics。InsightFace 的代码采用 MIT 许可证；按上游说明，其官方预训练模型仅供非商业研究使用，商业场景请先核对模型授权。
