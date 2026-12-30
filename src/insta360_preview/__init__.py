"""Live camera preview gated by face recognition and monitored by YOLO."""

from __future__ import annotations

import argparse
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from .capture import DEFAULT_DEVICE_NAME, CaptureService, PreviewConfig, list_input_devices
from .detection import DEFAULT_MODEL_PATH, DetectionConfig, DetectionService
from .music import (
    DEFAULT_ABSENCE_GRACE,
    DEFAULT_PLAYLIST_NAME,
    DEFAULT_SESSION_GRACE,
    MusicConfig,
    MusicService,
)
from .recognition import (
    DEFAULT_REFERENCE_PATH,
    DEFAULT_TARGET_NAME,
    RecognitionConfig,
    RecognitionService,
)


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须大于 0")
    return number


def _probability(value: str) -> float:
    number = float(value)
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError("必须在 (0, 1] 范围内")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="insta360-preview",
        description="通过人脸识别解锁 Apple Music，并由 YOLO 判断有人或无人来控制暂停与续播",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE_NAME,
        metavar="名称或索引",
        help=f"摄像头名称中的文字或 AVFoundation 视频设备索引（默认：{DEFAULT_DEVICE_NAME}）",
    )
    parser.add_argument("--width", type=_positive_int, default=1280, help="采集宽度（默认：1280）")
    parser.add_argument("--height", type=_positive_int, default=720, help="采集高度（默认：720）")
    parser.add_argument("--fps", type=_positive_float, default=30.0, help="采集帧率（默认：30）")
    parser.add_argument("--list-devices", action="store_true", help="列出可用的 AVFoundation 输入设备后退出")
    detection = parser.add_argument_group("YOLO26x 实时检测")
    detection.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        metavar="PATH",
        help=f"模型权重路径（默认：{DEFAULT_MODEL_PATH}）",
    )
    detection.add_argument("--imgsz", type=_positive_int, default=640, help="模型输入尺寸（默认：640）")
    detection.add_argument("--conf", type=_probability, default=0.25, help="检测置信度阈值（默认：0.25）")
    detection.add_argument(
        "--accelerator",
        choices=("auto", "mps", "cpu"),
        default="auto",
        help="PyTorch 推理设备；auto 优先使用 MPS（默认：auto）",
    )
    detection.add_argument("--fp32", action="store_true", help="在 MPS 上使用 FP32（默认使用更快的 FP16）")
    detection.add_argument("--no-detect", action="store_true", help="只显示画面，不加载 YOLO 模型")
    music = parser.add_argument_group("人脸识别 · 2 分钟授权 · Apple Music")
    music.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE_PATH,
        metavar="PATH",
        help=f"目标人物的清晰单人照片（默认：{DEFAULT_REFERENCE_PATH}）",
    )
    music.add_argument(
        "--target-name",
        default=DEFAULT_TARGET_NAME,
        metavar="NAME",
        help=f"识别成功后在画面和状态栏显示的名字（默认：{DEFAULT_TARGET_NAME}）",
    )
    music.add_argument(
        "--face-provider",
        choices=("auto", "coreml", "cpu"),
        default="auto",
        help="InsightFace 的 ONNX Runtime 后端（默认：auto，优先 CoreML）",
    )
    music.add_argument(
        "--similarity",
        type=_probability,
        default=0.45,
        help="目标人脸余弦相似度门槛；调高更严格（默认：0.45）",
    )
    music.add_argument(
        "--recognition-fps",
        type=_positive_float,
        default=5.0,
        help="每秒最多分析多少帧；不会拖慢摄像头预览（默认：5）",
    )
    music.add_argument(
        "--min-face-size",
        type=_positive_int,
        default=48,
        help="参与身份比较的人脸最小边长（原图像素，默认：48）",
    )
    music.add_argument(
        "--confirm-hits",
        type=_positive_int,
        default=3,
        help="连续多少次识别到目标后才开始播放（默认：3）",
    )
    music.add_argument(
        "--absence-grace",
        type=_positive_float,
        default=DEFAULT_ABSENCE_GRACE,
        help=(
            "YOLO 连续多久没有检测到任何人才确认画面无人并暂停，单位秒"
            f"（默认：{DEFAULT_ABSENCE_GRACE:g}）"
        ),
    )
    music.add_argument(
        "--session-grace",
        type=_positive_float,
        default=DEFAULT_SESSION_GRACE,
        help=(
            "暂停后保留授权的秒数；期限内 YOLO 检测到任何人都会续播原曲，"
            f"超时后需重新识别目标并随机换歌（默认：{DEFAULT_SESSION_GRACE:g}）"
        ),
    )
    music.add_argument(
        "--no-recognition",
        action="store_true",
        help="关闭人脸识别和音乐控制；仅用于预览或 YOLO 调试",
    )
    music.add_argument(
        "--playlist",
        default=DEFAULT_PLAYLIST_NAME,
        metavar="歌单名",
        help=f"人脸授权后从此歌单随机播放一首，超时重验时排除刚暂停的曲目（默认：{DEFAULT_PLAYLIST_NAME}）",
    )
    music.add_argument(
        "--no-music",
        "--no-audio",
        dest="no_music",
        action="store_true",
        help="保留识别与 YOLO，但不控制 Apple Music",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        try:
            devices = list_input_devices()
        except Exception as exc:  # noqa: BLE001 - CLI should report backend failures cleanly.
            parser.exit(1, f"无法枚举摄像头：{exc}\n")
        if not devices:
            print("未发现可用输入设备。请检查 USB 连接和终端/应用的相机权限。")
            return 0
        for device in devices:
            media = ",".join(device.media_types)
            print(f"{device.name:>2}  {media:<10}  {device.description}")
        return 0

    config = PreviewConfig(
        source=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    controls_music = not args.no_music and not args.no_recognition
    if controls_music and args.no_detect:
        parser.error("控制音乐需要 YOLO 判断有人或无人；只预览时请同时传 --no-music 或 --no-recognition")
    if not args.no_detect and not args.model.expanduser().is_file():
        parser.error(f"模型文件不存在：{args.model}")
    if not args.no_recognition:
        if args.reference is None:
            parser.error("请使用 --reference 指定目标人物的清晰单人照片")
        if not args.reference.expanduser().is_file():
            parser.error(f"目标参考照片不存在：{args.reference}；请使用 --reference 指定照片")

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Face Music")
    app.setApplicationDisplayName("目标人脸识别 · Apple Music")
    app.setQuitOnLastWindowClosed(True)

    # Import after QApplication exists so Qt initializes its macOS integration once.
    from .window import PreviewWindow

    service = CaptureService(config)
    detector = None
    recognizer = None
    music = None
    if not args.no_detect:
        detection_config = DetectionConfig(
            model_path=args.model,
            imgsz=args.imgsz,
            confidence=args.conf,
            device=args.accelerator,
            fp32=args.fp32,
        )
        detector = DetectionService(service, detection_config)
    if not args.no_recognition:
        recognition_config = RecognitionConfig(
            target_name=args.target_name,
            reference_path=args.reference,
            similarity_threshold=args.similarity,
            min_face_pixels=args.min_face_size,
            max_analysis_fps=args.recognition_fps,
            provider=args.face_provider,
        )
        recognizer = RecognitionService(service, recognition_config)
        if controls_music:
            assert detector is not None
            music = MusicService(
                recognizer,
                detector,
                MusicConfig(
                    playlist=args.playlist,
                    confirm_hits=args.confirm_hits,
                    absence_grace=args.absence_grace,
                    session_grace=args.session_grace,
                ),
            )
    window = PreviewWindow(service, config, detector=detector, recognizer=recognizer, music=music)
    service.start()
    if detector is not None:
        detector.start()
    if recognizer is not None:
        recognizer.start()
    if music is not None:
        music.start()
    app.aboutToQuit.connect(window.shutdown)

    # Let Python process Ctrl-C while Qt owns the native event loop.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal_timer = QTimer()
    signal_timer.start(200)
    signal_timer.timeout.connect(lambda: None)

    window.show()
    return app.exec()


__all__ = ["main"]
