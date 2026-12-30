"""Asynchronous YOLO26x object detection with Apple Metal (MPS) acceleration."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .capture import CaptureService

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path.home() / "Projects/Archive/x5_monitor/models/yolo26x.pt"


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    model_path: Path = DEFAULT_MODEL_PATH
    imgsz: int = 640
    confidence: float = 0.25
    device: str = "auto"
    fp32: bool = False


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    # Normalized (x1, y1, x2, y2), relative to the complete camera frame.
    box: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class DetectionBatch:
    frame_sequence: int
    detections: tuple[Detection, ...]
    inference_ms: float
    completed_at: float

    @property
    def person_present(self) -> bool:
        """Whether this batch contains a COCO person detection."""
        return any(
            detection.class_id == 0 or detection.label.strip().casefold() == "person"
            for detection in self.detections
        )


@dataclass(frozen=True, slots=True)
class DetectionStatus:
    state: str
    title: str
    device: str = ""
    precision: str = ""
    inference_ms: float = 0.0
    measured_fps: float = 0.0
    object_count: int = 0
    detail: str = ""


class DetectionService:
    """Run YOLO on the newest camera frame without blocking capture or painting.

    Inference is deliberately allowed to skip frames. The preview remains at
    camera frame rate while the overlay updates at the model's actual pace.
    """

    def __init__(self, capture: CaptureService, config: DetectionConfig) -> None:
        self._capture = capture
        self.config = config
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest_batch: DetectionBatch | None = None
        self._status = DetectionStatus(
            state="loading",
            title="正在加载 YOLO26x",
            device="MPS" if config.device in ("auto", "mps") else "CPU",
            precision="FP32" if config.fp32 or config.device == "cpu" else "FP16",
        )

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="yolo-detector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=4.0)

    def latest_batch(self) -> DetectionBatch | None:
        with self._lock:
            return self._latest_batch

    def status(self) -> DetectionStatus:
        with self._lock:
            return self._status

    def _set_status(self, status: DetectionStatus) -> None:
        with self._lock:
            self._status = status

    def _publish(self, batch: DetectionBatch, status: DetectionStatus) -> None:
        with self._lock:
            self._latest_batch = batch
            self._status = status

    def _run(self) -> None:
        try:
            device, display_device, precision = self._resolve_device()
            self._set_status(
                DetectionStatus(
                    state="loading",
                    title="正在加载 YOLO26x",
                    device=display_device,
                    precision=precision,
                )
            )

            model_path: Path = self.config.model_path.expanduser()
            if not model_path.is_file():
                raise FileNotFoundError(f"找不到模型文件：{model_path}")

            # Heavy imports stay off the GUI thread so the camera can appear immediately.
            import torch
            from ultralytics import YOLO

            model = YOLO(str(model_path), task="detect")
            if self._stop_event.is_set():
                return

            self._set_status(
                DetectionStatus(
                    state="loading",
                    title=f"正在预热 {display_device}",
                    device=display_device,
                    precision=precision,
                )
            )

            last_sequence = -1
            latencies: deque[float] = deque(maxlen=12)
            warmup_done = False

            while not self._stop_event.is_set():
                packet = self._capture.latest_frame()
                if packet is None or packet.sequence == last_sequence:
                    self._stop_event.wait(0.002)
                    continue
                last_sequence = packet.sequence

                predict_args: dict[str, object] = {
                    "source": packet.bgr,
                    "device": device,
                    "imgsz": self.config.imgsz,
                    "conf": self.config.confidence,
                    "verbose": False,
                }
                if device == "mps" and not self.config.fp32:
                    predict_args["quantize"] = 16

                started = time.perf_counter()
                results = model.predict(**predict_args)
                if device == "mps":
                    torch.mps.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if self._stop_event.is_set():
                    return

                detections = self._extract(results[0], model.names, packet.image.width(), packet.image.height())
                completed_at = time.monotonic()

                if warmup_done:
                    latencies.append(elapsed_ms)
                warmup_done = True
                mean_ms = sum(latencies) / len(latencies) if latencies else elapsed_ms
                measured_fps = 1000.0 / mean_ms if latencies else 0.0

                batch = DetectionBatch(
                    frame_sequence=packet.sequence,
                    detections=detections,
                    inference_ms=elapsed_ms,
                    completed_at=completed_at,
                )
                status = DetectionStatus(
                    state="running",
                    title="YOLO26x 检测中",
                    device=display_device,
                    precision=precision,
                    inference_ms=mean_ms,
                    measured_fps=measured_fps,
                    object_count=len(detections),
                )
                self._publish(batch, status)
        except Exception as exc:  # noqa: BLE001 - surface detector failures without killing the preview.
            if self._stop_event.is_set():
                return
            logger.debug("YOLO detection failed", exc_info=True)
            text = " ".join(str(exc).split()) or type(exc).__name__
            self._set_status(
                DetectionStatus(
                    state="error",
                    title="YOLO26x 检测不可用",
                    device=self._status.device,
                    precision=self._status.precision,
                    detail=text[:180],
                )
            )

    def _resolve_device(self) -> tuple[str, str, str]:
        import torch

        if self.config.device == "cpu":
            return "cpu", "CPU", "FP32"

        mps_available = bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
        if self.config.device == "mps" and not mps_available:
            raise RuntimeError("当前 PyTorch 环境无法使用 MPS")
        if mps_available:
            return "mps", "MPS", "FP32" if self.config.fp32 else "FP16"
        return "cpu", "CPU", "FP32"

    @staticmethod
    def _extract(result: object, names: dict[int, str] | list[str], width: int, height: int) -> tuple[Detection, ...]:
        boxes = result.boxes  # type: ignore[attr-defined]
        if boxes is None or len(boxes) == 0:
            return ()

        coordinates = boxes.xyxy.detach().float().cpu().numpy()
        confidences = boxes.conf.detach().float().cpu().numpy()
        class_ids = boxes.cls.detach().float().cpu().numpy().astype(int)

        detections: list[Detection] = []
        for xyxy, confidence, class_id in zip(coordinates, confidences, class_ids, strict=True):
            x1 = min(1.0, max(0.0, float(xyxy[0]) / width))
            y1 = min(1.0, max(0.0, float(xyxy[1]) / height))
            x2 = min(1.0, max(0.0, float(xyxy[2]) / width))
            y2 = min(1.0, max(0.0, float(xyxy[3]) / height))
            label = names[int(class_id)]
            detections.append(
                Detection(
                    class_id=int(class_id),
                    label=str(label),
                    confidence=float(confidence),
                    box=(x1, y1, x2, y2),
                )
            )
        return tuple(detections)
