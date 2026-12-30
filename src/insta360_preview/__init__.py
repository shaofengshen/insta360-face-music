"""Insta360 X5 live preview application."""

from __future__ import annotations

import argparse
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from .capture import CaptureService, PreviewConfig, list_input_devices
from .detection import DEFAULT_MODEL_PATH, DetectionConfig, DetectionService
from .music import DEFAULT_TRACK_NAME, MusicConfig, MusicService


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
        description="持续显示 Insta360 X5 的 USB 实时画面，并在 MPS 上运行 YOLO26x 检测",
    )
    parser.add_argument(
        "--device",
        default="Insta360 X5",
        metavar="名称或索引",
        help="摄像头名称中的文字或 AVFoundation 视频设备索引（默认：Insta360 X5）",
    )
    parser.add_argument("--width", type=_positive_int, default=2880, help="采集宽度（默认：2880）")
    parser.add_argument("--height", type=_positive_int, default=1440, help="采集高度（默认：1440）")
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
    music = parser.add_argument_group("人员检测 · Apple Music")
    music.add_argument(
        "--track",
        default=DEFAULT_TRACK_NAME,
        metavar="曲名",
        help=f"检测到人时播放的 Apple Music 曲库或歌单中的乐曲（默认：{DEFAULT_TRACK_NAME}）",
    )
    music.add_argument(
        "--no-music",
        "--no-audio",
        dest="no_music",
        action="store_true",
        help="关闭检测到人时的 Apple Music 播放",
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
    if not args.no_detect and not args.model.expanduser().is_file():
        parser.error(f"模型文件不存在：{args.model}")

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Insta360 Preview")
    app.setApplicationDisplayName("Insta360 X5 · YOLO26x 实时检测")
    app.setQuitOnLastWindowClosed(True)

    # Import after QApplication exists so Qt initializes its macOS integration once.
    from .window import PreviewWindow

    service = CaptureService(config)
    detector = None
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
        if not args.no_music:
            music = MusicService(
                detector,
                MusicConfig(track=args.track),
            )
    window = PreviewWindow(service, config, detector, music)
    service.start()
    if detector is not None:
        detector.start()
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
