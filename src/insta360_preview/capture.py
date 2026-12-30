"""Threaded camera capture backed by FFmpeg's AVFoundation input."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import av
import numpy as np
from PySide6.QtGui import QImage

logger = logging.getLogger(__name__)

# Prefer the built-in camera while the Insta360 X5 is disconnected. The
# substring still matches the localized AVFoundation device description.
DEFAULT_DEVICE_NAME = "MacBook Pro"


@dataclass(frozen=True, slots=True)
class PreviewConfig:
    source: str = DEFAULT_DEVICE_NAME
    width: int = 1280
    height: int = 720
    fps: float = 30.0

    @property
    def target_description(self) -> str:
        fps = f"{self.fps:g}"
        return f"{self.source} · {self.width}×{self.height} @ {fps} fps"


@dataclass(frozen=True, slots=True)
class PreviewStatus:
    state: str
    title: str
    detail: str = ""
    measured_fps: float = 0.0
    width: int = 0
    height: int = 0


@dataclass(frozen=True, slots=True)
class FramePacket:
    """One camera frame shared by the preview and detector threads."""

    sequence: int
    image: QImage
    bgr: np.ndarray
    timestamp: float


def list_input_devices() -> list[av.DeviceInfo]:
    """Return the devices exposed by FFmpeg's AVFoundation backend."""
    return list(av.enumerate_input_devices("avfoundation"))


def _resolve_video_device(source: str) -> str | None:
    """Resolve a stable camera name to its current numeric device index."""
    if source.isdecimal():
        return source

    wanted = source.casefold()
    for device in list_input_devices():
        if "video" in device.media_types and wanted in device.description.casefold():
            return device.name
    return None


class CaptureService:
    """Capture frames on a worker thread and expose only the newest one.

    The GUI polls :meth:`latest_frame` on its own timer. If rendering is
    temporarily slower than the camera, stale frames are overwritten instead
    of accumulating in a queue, which keeps latency and memory bounded.
    """

    def __init__(self, config: PreviewConfig) -> None:
        self.config = config
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._latest_packet: FramePacket | None = None
        self._status = PreviewStatus(
            state="connecting",
            title="正在查找摄像头",
            detail=config.target_description,
        )

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.5)

    def latest_frame(self) -> FramePacket | None:
        with self._lock:
            return self._latest_packet

    def status(self) -> PreviewStatus:
        with self._lock:
            return self._status

    def _set_status(self, status: PreviewStatus) -> None:
        with self._lock:
            self._status = status

    def _publish_frame(self, image: QImage, bgr: np.ndarray, measured_fps: float) -> None:
        cfg = self.config
        status = PreviewStatus(
            state="running",
            title="实时预览",
            detail=f"{cfg.source} · {image.width()}×{image.height()} @ {cfg.fps:g} fps",
            measured_fps=measured_fps,
            width=image.width(),
            height=image.height(),
        )
        with self._lock:
            self._sequence += 1
            self._latest_packet = FramePacket(
                sequence=self._sequence,
                image=image,
                bgr=bgr,
                timestamp=time.monotonic(),
            )
            self._status = status

    def _run(self) -> None:
        cfg = self.config
        while not self._stop_event.is_set():
            self._set_status(
                PreviewStatus(
                    state="connecting",
                    title="正在连接摄像头",
                    detail=cfg.target_description,
                )
            )
            container: av.container.InputContainer | None = None
            try:
                device_id = _resolve_video_device(cfg.source)
                if device_id is None:
                    self._set_status(
                        PreviewStatus(
                            state="waiting",
                            title="等待摄像头",
                            detail=f"未检测到 {cfg.source}，连接后会自动开始显示",
                        )
                    )
                    self._stop_event.wait(1.0)
                    continue

                options = {
                    "framerate": f"{cfg.fps:g}",
                    "video_size": f"{cfg.width}x{cfg.height}",
                    "pixel_format": "uyvy422",
                }
                container = av.open(device_id, format="avfoundation", options=options)
                self._consume(container)
                if not self._stop_event.is_set():
                    raise EOFError("摄像头视频流已结束")
            except Exception as exc:  # noqa: BLE001 - worker must survive device errors and reconnect.
                if self._stop_event.is_set():
                    break
                logger.debug("Camera capture failed", exc_info=True)
                self._set_status(
                    PreviewStatus(
                        state="waiting",
                        title="画面已中断，正在重连",
                        detail=self._friendly_error(exc),
                    )
                )
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:  # noqa: BLE001 - best-effort cleanup after unplug.
                        logger.debug("Error while closing camera", exc_info=True)

            self._stop_event.wait(1.0)

    def _consume(self, container: av.container.InputContainer) -> None:
        cfg = self.config
        if not container.streams.video:
            raise RuntimeError("摄像头没有返回视频流")

        stream = container.streams.video[0]
        actual_width = stream.codec_context.width
        actual_height = stream.codec_context.height
        if (actual_width, actual_height) != (cfg.width, cfg.height):
            raise RuntimeError(
                f"摄像头返回了 {actual_width}×{actual_height}，"
                f"而不是请求的 {cfg.width}×{cfg.height}"
            )

        measured_fps = 0.0
        sample_started: float | None = None
        sample_frames = 0

        for frame in container.decode(video=0):
            if self._stop_event.is_set():
                return

            bgr = frame.to_ndarray(format="bgr24")
            if not bgr.flags.c_contiguous:
                bgr = np.ascontiguousarray(bgr)
            height, width = bgr.shape[:2]
            # QImage does not own NumPy's buffer, so copy before reusing it.
            image = QImage(
                bgr.data,
                width,
                height,
                bgr.strides[0],
                QImage.Format.Format_BGR888,
            ).copy()

            now = time.monotonic()
            if sample_started is None:
                sample_started = now
            sample_frames += 1
            elapsed = now - sample_started
            if elapsed >= 1.0:
                measured_fps = sample_frames / elapsed
                sample_started = now
                sample_frames = 0

            self._publish_frame(image, bgr, measured_fps)

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        text = " ".join(str(exc).split())
        if not text:
            text = type(exc).__name__
        return f"{text[:150]}；稍后自动重试"
