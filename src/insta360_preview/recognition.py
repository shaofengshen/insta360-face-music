"""Asynchronous face recognition against one enrolled target person."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .capture import CaptureService

logger = logging.getLogger(__name__)

DEFAULT_TARGET_NAME = "shaofeng"
DEFAULT_REFERENCE_PATH = Path(__file__).resolve().parents[2] / "references" / f"{DEFAULT_TARGET_NAME}.jpg"


@dataclass(frozen=True, slots=True)
class RecognitionConfig:
    target_name: str = DEFAULT_TARGET_NAME
    reference_path: Path = DEFAULT_REFERENCE_PATH
    model_name: str = "buffalo_l"
    similarity_threshold: float = 0.45
    detector_threshold: float = 0.5
    detector_size: int = 640
    min_face_pixels: int = 48
    max_analysis_fps: float = 5.0
    provider: str = "auto"


@dataclass(frozen=True, slots=True)
class FaceObservation:
    # Normalized (x1, y1, x2, y2), relative to the complete camera frame.
    box: tuple[float, float, float, float]
    detection_score: float
    # None means the face was too small to compare safely with the target.
    similarity: float | None
    matched: bool


@dataclass(frozen=True, slots=True)
class RecognitionBatch:
    frame_sequence: int
    faces: tuple[FaceObservation, ...]
    target_present: bool
    best_similarity: float | None
    inference_ms: float
    completed_at: float


@dataclass(frozen=True, slots=True)
class RecognitionStatus:
    state: str
    title: str
    provider: str = ""
    inference_ms: float = 0.0
    measured_fps: float = 0.0
    face_count: int = 0
    best_similarity: float | None = None
    target_present: bool = False
    detail: str = ""


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Return cosine similarity for two finite, non-zero embeddings."""
    left = np.asarray(first, dtype=np.float32).reshape(-1)
    right = np.asarray(second, dtype=np.float32).reshape(-1)
    if left.size == 0 or left.shape != right.shape:
        raise ValueError("人脸特征维度不一致")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("人脸特征包含无效数值")
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("人脸特征长度为零")
    return float(np.dot(left, right) / (left_norm * right_norm))


class RecognitionService:
    """Detect faces and compare their embeddings with one reference photo.

    The service keeps only the newest analysis result. A camera frame may be
    skipped while CoreML/ONNX Runtime is busy, so the UI and playback decision
    never build up a queue of stale frames.
    """

    def __init__(self, capture: CaptureService, config: RecognitionConfig) -> None:
        self._capture = capture
        self.config = config
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest_batch: RecognitionBatch | None = None
        self._status = RecognitionStatus(state="loading", title="正在加载人脸识别模型")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="face-recognition", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=8.0)

    def latest_batch(self) -> RecognitionBatch | None:
        with self._lock:
            return self._latest_batch

    def status(self) -> RecognitionStatus:
        with self._lock:
            return self._status

    def _set_status(self, status: RecognitionStatus) -> None:
        with self._lock:
            self._status = status

    def _publish(self, batch: RecognitionBatch, status: RecognitionStatus) -> None:
        with self._lock:
            self._latest_batch = batch
            self._status = status

    def _run(self) -> None:
        try:
            import cv2
            from insightface.app import FaceAnalysis

            target_name = self.config.target_name.strip() or DEFAULT_TARGET_NAME
            reference_path = self.config.reference_path.expanduser().resolve()
            reference = self._read_image(reference_path, cv2)

            self._set_status(
                RecognitionStatus(
                    state="loading",
                    title=f"正在加载 {self.config.model_name}",
                    detail="首次使用会下载官方模型到 ~/.insightface",
                )
            )
            kwargs: dict[str, object] = {
                "allowed_modules": ["detection", "recognition"],
            }
            if self.config.provider == "coreml":
                kwargs["providers"] = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            elif self.config.provider == "cpu":
                kwargs["providers"] = ["CPUExecutionProvider"]

            app = FaceAnalysis(name=self.config.model_name, **kwargs)
            if self._stop_event.is_set():
                return
            self._set_status(
                RecognitionStatus(
                    state="loading",
                    title="正在准备检测与识别模型",
                    detail=f"正在读取 {target_name} 的参考照片",
                )
            )
            size = (self.config.detector_size, self.config.detector_size)
            app.prepare(
                ctx_id=0,
                det_thresh=self.config.detector_threshold,
                det_size=size,
            )
            provider = self._active_provider(app)
            if self._stop_event.is_set():
                return

            # Registration deliberately requires one unambiguous face. Choosing
            # the largest face from a group photo could silently enroll a stranger.
            reference_faces = app.get(reference)
            if len(reference_faces) != 1:
                if not reference_faces:
                    raise ValueError("目标参考照片中未检测到人脸")
                raise ValueError(f"目标参考照片中检测到 {len(reference_faces)} 张脸，请使用仅含目标一人的照片")
            reference_embedding = np.asarray(reference_faces[0].normed_embedding, dtype=np.float32)
            if reference_embedding.size == 0 or not np.isfinite(reference_embedding).all():
                raise ValueError("目标参考照片未能生成有效的人脸特征")

            self._set_status(
                RecognitionStatus(
                    state="running",
                    title="正在等待画面",
                    provider=provider,
                    detail=f"已登记 {target_name} 的参考照片",
                )
            )

            last_sequence = -1
            next_analysis = 0.0
            latencies: deque[float] = deque(maxlen=16)
            warmup_done = False
            interval = 1.0 / self.config.max_analysis_fps

            while not self._stop_event.is_set():
                packet = self._capture.latest_frame()
                now = time.monotonic()
                if packet is None or packet.sequence == last_sequence or now < next_analysis:
                    self._stop_event.wait(0.004)
                    continue
                last_sequence = packet.sequence
                next_analysis = now + interval

                started = time.perf_counter()
                faces = app.get(packet.bgr)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if self._stop_event.is_set():
                    return

                observations = self._observations(faces, reference_embedding, packet.image.width(), packet.image.height())
                best_similarity = max(
                    (face.similarity for face in observations if face.similarity is not None),
                    default=None,
                )
                target_present = any(face.matched for face in observations)
                completed_at = time.monotonic()

                if warmup_done:
                    latencies.append(elapsed_ms)
                warmup_done = True
                mean_ms = sum(latencies) / len(latencies) if latencies else elapsed_ms
                measured_fps = 1000.0 / mean_ms if latencies else 0.0
                batch = RecognitionBatch(
                    frame_sequence=packet.sequence,
                    faces=observations,
                    target_present=target_present,
                    best_similarity=best_similarity,
                    inference_ms=elapsed_ms,
                    completed_at=completed_at,
                )
                status = RecognitionStatus(
                    state="running",
                    title=f"已识别 {target_name}" if target_present else f"未识别到 {target_name}",
                    provider=provider,
                    inference_ms=mean_ms,
                    measured_fps=measured_fps,
                    face_count=len(observations),
                    best_similarity=best_similarity,
                    target_present=target_present,
                )
                self._publish(batch, status)
        except Exception as exc:  # noqa: BLE001 - surface failures without killing camera preview.
            if self._stop_event.is_set():
                return
            logger.debug("Face recognition failed", exc_info=True)
            message = " ".join(str(exc).split()) or type(exc).__name__
            self._set_status(
                RecognitionStatus(
                    state="error",
                    title="人脸识别不可用",
                    provider=self._status.provider,
                    detail=message[:180],
                )
            )

    def _observations(
        self,
        faces: object,
        reference_embedding: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[FaceObservation, ...]:
        observations: list[FaceObservation] = []
        for face in faces:  # type: ignore[union-attr]
            coordinates = np.asarray(face.bbox, dtype=np.float32).reshape(-1)
            if coordinates.size < 4:
                continue
            x1, y1, x2, y2 = (float(value) for value in coordinates[:4])
            face_min_side = min(max(0.0, x2 - x1), max(0.0, y2 - y1))
            embedding = getattr(face, "normed_embedding", None)
            similarity: float | None = None
            if face_min_side >= self.config.min_face_pixels and embedding is not None:
                try:
                    similarity = cosine_similarity(reference_embedding, np.asarray(embedding, dtype=np.float32))
                except ValueError:
                    logger.debug("Ignoring an invalid face embedding", exc_info=True)
            observations.append(
                FaceObservation(
                    box=(
                        min(1.0, max(0.0, x1 / width)),
                        min(1.0, max(0.0, y1 / height)),
                        min(1.0, max(0.0, x2 / width)),
                        min(1.0, max(0.0, y2 / height)),
                    ),
                    detection_score=float(face.det_score),
                    similarity=similarity,
                    matched=similarity is not None and similarity >= self.config.similarity_threshold,
                )
            )
        return tuple(observations)

    @staticmethod
    def _read_image(path: Path, cv2: object) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"找不到目标参考照片：{path}")
        # imdecode handles Unicode paths reliably on macOS, unlike cv2.imread.
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)  # type: ignore[attr-defined]
        if image is None or image.size == 0:
            raise ValueError(f"无法读取目标参考照片：{path}")
        return image

    @staticmethod
    def _active_provider(app: object) -> str:
        models = getattr(app, "models", {})
        for task in ("recognition", "detection"):
            model = models.get(task)
            session = getattr(model, "session", None)
            get_providers = getattr(session, "get_providers", None)
            if callable(get_providers):
                providers = get_providers()
                if providers:
                    name = str(providers[0]).removesuffix("ExecutionProvider")
                    return {"CoreML": "CoreML", "CPU": "CPU", "CUDA": "CUDA"}.get(name, name)
        return "未知后端"
