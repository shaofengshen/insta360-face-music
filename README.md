# insta360-face-music

一个运行在 macOS 上的摄像头音乐联动程序：**人脸识别是钥匙，YOLO 是 presence 传感器，2 分钟是暂停后的授权宽限期。**

程序使用 InsightFace 确认画面中的人是 `shaofeng`，使用 YOLO26x 的 `person` 类判断画面中是否有人。授权后通过 AppleScript 控制 Apple Music 的歌单“**谢霆锋 - Viva**”。

## 运行规则

1. **初始解锁。** YOLO 正在工作且检测到人时，画面中的人脸需要连续命中 `shaofeng`（默认 3 个新的识别批次）。确认后，从“谢霆锋 - Viva”的启用曲目中随机选一首，从头播放一次。
2. **有人就继续。** 获得授权后由 YOLO 决定是否有人，不再持续用人脸识别控制播放。只要 YOLO 还检测到任意一个 `person`，音乐就继续；即使画面里的其他人不是 `shaofeng` 也一样。YOLO 无法区分 `shaofeng` 和其他人，因此它只能在所有人都离开画面后判断为无人。
3. **确认无人后暂停。** YOLO 连续 `--absence-grace` 秒（默认 2 秒）没有确认任何人时，程序暂停自己正在播放的曲目。确认无人期间，孤立的一批 `person` 误检不会清零计时；连续两批检测到 `person` 才会取消待执行的暂停。保留当前歌曲和播放进度，并从成功暂停时开始计算授权宽限期。其他类别（如 `car`、`chair`）不算有人。
4. **2 分钟内回来。** 从暂停时开始 `--session-grace` 秒（默认 120 秒）内，只要 YOLO 重新检测到任何人，程序就直接恢复刚才暂停的同一首歌和播放进度。不调用人脸识别确认身份；回来的人可以不是 `shaofeng`。
5. **超过 2 分钟。** 宽限期结束时如果画面仍然无人，本轮授权失效，音乐保持暂停。之后出现陌生人只会让程序等待，不会播放或恢复音乐。
6. **超时后重新解锁。** 授权失效后，需要再次连续识别为 `shaofeng` 才触发音乐。程序会从歌单中随机选一首与刚才暂停曲目不同的启用曲目，从头播放。如果歌单只有这一首候选曲目，会报错并在目标仍可见时重试，不会假装换了一首。
7. **下一轮重新计时。** 2 分钟内续播成功后，新的无人状态会开启一轮新的宽限期，不会沿用上一次的截止时间。
8. **同一轮授权内跟随正在播放的曲目。** 只要本轮授权仍然有效，用户在 Apple Music 里切到其他正在播放的歌曲后，程序会把新曲目作为当前受控曲目；之后确认无人时暂停实际正在播放的新歌。自然播完或被用户手动暂停后，程序不会强行续播。Apple Music 在启动或缓冲时短暂返回的其他状态不会被立即当成停止；连续两次轮询都确认暂停或停止后才会放手。程序退出时会尝试暂停本轮仍受控制的曲目。

正常路径可以写成：

```text
shaofeng 人脸确认 + YOLO 有人
  -> 随机播放歌单曲目
YOLO 持续有人（包括只有其他人）
  -> 继续播放
YOLO 连续无人达到防抖时间
  -> 暂停原曲并开始 120 秒计时
计时内 YOLO 检测到任何人
  -> 不找人脸，续播原曲并保留进度
计时内一直无人
  -> 授权失效，保持暂停
失效后再次识别 shaofeng + YOLO 有人
  -> 排除暂停曲目，随机换一首从头播放
```

## 环境与准备

- macOS、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。
- 已登录且能播放目标歌单的 Apple Music。
- 已安装并允许终端或运行宿主访问摄像头。
- 默认参考照片是 `references/shaofeng.jpg`。该目录被 Git 忽略，需要自行放置清晰、光线均匀、只包含目标一人的正脸照片，或用 `--reference` 指定。
- 默认 YOLO 权重是 `~/Projects/Archive/x5_monitor/models/yolo26x.pt`。可以使用已有权重，或用 `--model` 指定兼容的检测模型。
- InsightFace 首次使用会下载 `buffalo_l`，并可能请求摄像头权限；首次控制 Apple Music 时，macOS 可能请求自动化权限。

安装依赖并运行完整联动：

```bash
uv sync
uv run insta360-preview
```

默认同时启动摄像头、YOLO26x、人脸识别和音乐控制。控制音乐时，YOLO 和人脸识别都是必需的；单独传 `--no-detect` 会被命令行拒绝，避免出现没有人负责监看 presence 的播放状态。

只验证画面和人脸识别、不加载 YOLO 也不控制音乐：

```bash
uv run insta360-preview --no-detect --no-music
```

只验证 YOLO，不做人脸识别也不控制音乐：

```bash
uv run insta360-preview --no-recognition
```

只做摄像头预览：

```bash
uv run insta360-preview --no-detect --no-recognition
```

## 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--device` | `MacBook Pro` | 摄像头名称中的文字或 AVFoundation 视频设备索引 |
| `--reference PATH` | `references/shaofeng.jpg` | 目标人物单人参考照片 |
| `--target-name NAME` | `shaofeng` | 人脸标签和重新授权提示中的目标名 |
| `--similarity` | `0.45` | 人脸余弦相似度门槛；相似度不是概率 |
| `--confirm-hits` | `3` | 初次或超时后授权所需的连续人脸命中批次数 |
| `--recognition-fps` | `5` | 人脸识别每秒最多处理的帧数 |
| `--min-face-size` | `48` | 参与身份比较的最小人脸边长（原图像素） |
| `--model PATH` | 见上 | YOLO 权重路径；控制音乐时必须可用 |
| `--conf` | `0.25` | YOLO 置信度门槛，只统计通过的 `person` 框 |
| `--absence-grace` | `2` | YOLO 连续无人多久后确认离开并暂停，单位秒 |
| `--session-grace` | `120` | 成功暂停后保留授权、可直接续播的秒数 |
| `--playlist` | `谢霆锋 - Viva` | Apple Music 用户歌单名 |
| `--face-provider` | `auto` | InsightFace 的 `auto`、`coreml` 或 `cpu` 后端 |
| `--accelerator` | `auto` | YOLO 的 `auto`、`mps` 或 `cpu` 设备 |
| `--no-music` | 关闭 | 保留识别和 YOLO，不控制 Apple Music |
| `--no-detect` | 关闭 | 不加载 YOLO；只能配合 `--no-music` 或 `--no-recognition` |
| `--no-recognition` | 关闭 | 不做人脸识别，同时不创建音乐控制 |

`--absence-grace` 是防抖时间：摄像头短暂漏检一帧不会马上暂停，空房间里偶发的单帧 `person` 误检也不会反复重置无人计时。`--session-grace` 从程序确认无人并成功暂停后计时，不从最后一个有人画面计时。YOLO 报错、停止或超过 5 秒没有新结果时，程序不会把旧结果当作持续有人；确认离开后会暂停并重试。

## 界面

画面叠加 YOLO 通用目标框和人脸框，绿色人脸表示匹配 `shaofeng`。底部状态栏显示预览帧率、推理后端与耗时、人脸数量、最高相似度以及 YOLO 目标数。标题会显示“正在播放”、 “音乐已暂停”、 “正在续播”或 Apple Music / YOLO 不可用。

| 操作 | 效果 |
| --- | --- |
| 双击画面，或按 `F`、`F11` | 切换全屏与窗口 |
| `Esc` | 退出全屏 |
| `Q` 或 `Command-Q` | 退出；尝试暂停程序启动且仍受控制的曲目 |

## 故障排查

| 现象 | 检查方向 |
| --- | --- |
| 启动提示模型文件不存在 | 用 `--model` 指向 YOLO26x 权重；控制音乐不能关闭 YOLO |
| 启动提示参考照片不存在或人脸不可用 | 检查 `--reference`；登记照片必须恰好有一张清晰正脸 |
| 标题显示 YOLO 不可用 | 检查 PyTorch / MPS 后端和模型文件；此时不会把旧检测结果当作有人，音乐会按无人处理 |
| 其他人出现也不能续播 | 必须在暂停后 120 秒内；超时后必须识别 `shaofeng` |
| 超时后播放失败并提示没有其他曲目 | 歌单除刚暂停曲目外至少还需要一首已启用曲目 |
| 标题显示 Apple Music 不可用 | 检查已登录、歌单名、歌单至少两首可播放曲目，以及“系统设置 → 隐私与安全性 → 自动化”权限 |
| 人脸一直不匹配 | 查看最高相似度与“人脸过小”标签，改善光线、角度和距离，或结合实际样本调整 `--similarity`、`--min-face-size` |

## 测试

```bash
uv run python -m unittest discover -s tests -v
```

单元测试不依赖真实摄像头、模型权重或 Apple Music。音乐测试通过可变的人脸/目标检测输入和假音乐后端覆盖：目标未确认不播放、只有其他人时继续播放、非 `person` 类别不算有人、YOLO 确认无人后暂停、孤立的 `person` 误检不会无限重置暂停计时、真人连续出现会取消暂停、播放状态的单次瞬时变化不会让程序过早放弃曲目、授权期间切换多首歌以及暂停瞬间切歌后仍会暂停实际播放的新曲目、任何人可在宽限期内续播原曲、检测器故障按无人处理、超时后陌生人不能播放、重新识别 `shaofeng` 后排除原曲并换歌，以及不接管用户手动暂停的播放。

真实摄像头采集、YOLO 与人脸模型的并行性能、AppleScript 自动化权限仍需在目标 Mac 上实机验证。

## 项目结构

- `src/insta360_preview/__init__.py`：命令行校验、服务创建与 Qt 生命周期。
- `src/insta360_preview/capture.py`：摄像头采集、最新帧共享、重连。
- `src/insta360_preview/detection.py`：YOLO26x 推理及 `person` 存在性判断。
- `src/insta360_preview/recognition.py`：InsightFace 加载、目标登记与匹配。
- `src/insta360_preview/music.py`：人脸授权、YOLO presence、120 秒宽限期、随机换歌及 Apple Music 播放所有权。
- `src/insta360_preview/window.py`：画面叠框、状态显示与快捷键。
- `tests/`：不依赖摄像头、模型或音乐应用的单元测试。
