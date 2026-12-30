"""PySide6 window, live video painting, and detection overlays."""

from __future__ import annotations

import time

from PySide6.QtCore import QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCloseEvent,
    QFont,
    QFontMetrics,
    QImage,
    QKeyEvent,
    QPainter,
    QPen,
    QResizeEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QSizePolicy, QVBoxLayout, QWidget

from .capture import CaptureService, PreviewConfig, PreviewStatus
from .detection import Detection, DetectionService, DetectionStatus
from .music import MusicService, MusicStatus
from .recognition import FaceObservation, RecognitionBatch, RecognitionService, RecognitionStatus

BOX_STALE_AFTER_SECONDS = 1.5


class VideoSurface(QWidget):
    """Paint the newest frame, then overlay detection and face-recognition boxes."""

    double_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._detections: tuple[Detection, ...] = ()
        self._recognitions: tuple[FaceObservation, ...] = ()
        self._target_name = "目标人物"
        self._status = PreviewStatus(state="connecting", title="正在准备预览")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, image: QImage | None) -> None:
        self._image = image
        self.update()

    def set_detections(self, detections: tuple[Detection, ...]) -> None:
        if detections == self._detections:
            return
        self._detections = detections
        if self._image is not None:
            self.update()

    def set_recognitions(self, recognitions: tuple[FaceObservation, ...]) -> None:
        if recognitions == self._recognitions:
            return
        self._recognitions = recognitions
        if self._image is not None:
            self.update()

    def set_target_name(self, target_name: str) -> None:
        self._target_name = target_name.strip() or "目标人物"
        if self._image is not None:
            self.update()

    def set_status(self, status: PreviewStatus) -> None:
        self._status = status
        if self._image is None:
            self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#07090c"))

        if self._image is not None and not self._image.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            source_width = self._image.width()
            source_height = self._image.height()
            scale = min(self.width() / source_width, self.height() / source_height)
            draw_width = source_width * scale
            draw_height = source_height * scale
            target = QRectF(
                (self.width() - draw_width) / 2.0,
                (self.height() - draw_height) / 2.0,
                draw_width,
                draw_height,
            )
            painter.drawImage(target, self._image)
            if self._detections:
                self._paint_detections(painter, target)
            if self._recognitions:
                self._paint_recognitions(painter, target)
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        title_font = QFont()
        title_font.setPixelSize(24)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor("#e8edf2"))
        center_y = self.height() / 2.0
        title_rect = QRectF(40, center_y - 52, self.width() - 80, 40)
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, self._status.title)

        detail_font = QFont()
        detail_font.setPixelSize(15)
        painter.setFont(detail_font)
        painter.setPen(QColor("#8793a1"))
        detail_rect = QRectF(40, center_y - 2, self.width() - 80, 64)
        painter.drawText(
            detail_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            self._status.detail,
        )

    def _paint_detections(self, painter: QPainter, target: QRectF) -> None:
        painter.save()
        painter.setClipRect(target)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        font = QFont()
        font.setPixelSize(max(12, min(17, int(target.width() / 85))))
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        border_width = max(1.8, min(3.2, target.width() / 580.0))

        for detection in self._detections:
            x1, y1, x2, y2 = detection.box
            box = QRectF(
                target.left() + x1 * target.width(),
                target.top() + y1 * target.height(),
                (x2 - x1) * target.width(),
                (y2 - y1) * target.height(),
            )
            if box.width() < 2 or box.height() < 2:
                continue

            hue = int((detection.class_id * 137.508) % 360)
            color = QColor.fromHsv(hue, 185, 255)
            pen = QPen(color, border_width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box, 4.0, 4.0)

            label = f"{detection.label}  {detection.confidence * 100:.0f}%"
            label_width = metrics.horizontalAdvance(label) + 14.0
            label_height = metrics.height() + 5.0
            label_x = max(target.left(), min(box.left(), target.right() - label_width))
            label_y = box.top() - label_height - 2.0
            if label_y < target.top():
                label_y = box.top() + 2.0
            label_y = max(target.top(), min(label_y, target.bottom() - label_height))
            label_rect = QRectF(label_x, label_y, label_width, label_height)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(label_rect, 4.0, 4.0)
            painter.setPen(QColor("#071018"))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.restore()

    def _paint_recognitions(self, painter: QPainter, target: QRectF) -> None:
        painter.save()
        painter.setClipRect(target)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        font = QFont()
        font.setPixelSize(max(13, min(18, int(target.width() / 80))))
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        border_width = max(2.2, min(4.0, target.width() / 500.0))

        for face in self._recognitions:
            x1, y1, x2, y2 = face.box
            box = QRectF(
                target.left() + x1 * target.width(),
                target.top() + y1 * target.height(),
                (x2 - x1) * target.width(),
                (y2 - y1) * target.height(),
            )
            if box.width() < 2 or box.height() < 2:
                continue

            color = QColor("#35e08a") if face.matched else QColor("#55b8ff")
            pen = QPen(color, border_width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box, 5.0, 5.0)

            if face.similarity is None:
                label = "人脸过小"
            elif face.matched:
                label = f"{self._target_name}  {face.similarity:.2f}"
            else:
                label = f"未匹配  {face.similarity:.2f}"
            label_width = metrics.horizontalAdvance(label) + 16.0
            label_height = metrics.height() + 6.0
            label_x = max(target.left(), min(box.left(), target.right() - label_width))
            label_y = box.bottom() + 2.0
            if label_y + label_height > target.bottom():
                label_y = box.top() - label_height - 2.0
            label_y = max(target.top(), min(label_y, target.bottom() - label_height))
            label_rect = QRectF(label_x, label_y, label_width, label_height)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(label_rect, 4.0, 4.0)
            painter.setPen(QColor("#071018"))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.restore()

    def mouseDoubleClickEvent(self, _event: object) -> None:
        self.double_clicked.emit()


class PreviewWindow(QMainWindow):
    def __init__(
        self,
        service: CaptureService,
        config: PreviewConfig,
        detector: DetectionService | None = None,
        recognizer: RecognitionService | None = None,
        music: MusicService | None = None,
    ) -> None:
        super().__init__()
        self._service = service
        self._config = config
        self._detector = detector
        self._recognizer = recognizer
        self._music = music
        self._last_sequence = -1
        self._last_state = ""
        self._last_statuses: tuple[
            PreviewStatus,
            DetectionStatus | None,
            RecognitionStatus | None,
            MusicStatus | None,
        ] | None = None
        self._last_batch_key: tuple[int, float] | None = None
        self._last_recognition_key: tuple[int, float] | None = None

        if recognizer is not None:
            target_name = recognizer.config.target_name.strip() or "目标人物"
            suffix = f"{target_name} · 人脸识别"
        else:
            target_name = "目标人物"
            suffix = "YOLO26x 实时检测" if detector is not None else "实时预览"
        self._target_name = target_name
        self.setWindowTitle(f"{config.source} · {suffix}")
        self.setMinimumSize(640, 400)
        self.setStyleSheet("QMainWindow { background-color: #07090c; }")

        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self._surface = VideoSurface(root)
        if recognizer is not None:
            self._surface.set_target_name(target_name)
        self._surface.double_clicked.connect(self._toggle_fullscreen)
        root_layout.addWidget(self._surface, 1)

        footer = QWidget(root)
        footer.setObjectName("footer")
        footer.setFixedHeight(42)
        footer.setStyleSheet(
            "#footer { background-color: #101419; border-top: 1px solid #1d252e; }"
            "#footer QLabel { color: #aeb9c6; font-size: 13px; background: transparent; }"
        )
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(18, 0, 18, 0)
        footer_layout.setSpacing(9)

        self._dot = QLabel("●", footer)
        self._title = QLabel(footer)
        self._title.setStyleSheet("color: #e8edf2; font-weight: 600;")
        self._metrics = QLabel(footer)
        self._hint = QLabel("双击或 F 全屏  ·  Q 退出", footer)
        self._hint.setStyleSheet("color: #65717f;")
        footer_layout.addWidget(self._dot)
        footer_layout.addWidget(self._title)
        footer_layout.addStretch(1)
        footer_layout.addWidget(self._metrics)
        footer_layout.addWidget(self._hint)
        root_layout.addWidget(footer)

        self.setCentralWidget(root)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._place_initially()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def _place_initially(self) -> None:
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is None:
            self.resize(1280, 682)
            return
        width = min(1280, max(640, int(available.width() * 0.84)))
        height = width // 2 + 42
        self.resize(width, height)
        self.move(
            available.x() + (available.width() - width) // 2,
            available.y() + (available.height() - height) // 2,
        )

    def _refresh(self) -> None:
        capture_status = self._service.status()
        detection_status = self._detector.status() if self._detector is not None else None
        recognition_status = self._recognizer.status() if self._recognizer is not None else None
        music_status = self._music.status() if self._music is not None else None
        statuses = (capture_status, detection_status, recognition_status, music_status)
        if statuses != self._last_statuses:
            self._update_status(capture_status, detection_status, recognition_status, music_status)
            self._last_statuses = statuses

        packet = self._service.latest_frame()
        if capture_status.state == "running" and packet is not None and packet.sequence != self._last_sequence:
            self._last_sequence = packet.sequence
            self._surface.set_frame(packet.image)
        elif capture_status.state != "running" and self._last_state == "running":
            # Never leave a frozen image or boxes on screen while reconnecting.
            self._surface.set_frame(None)
            self._surface.set_detections(())
            self._surface.set_recognitions(())
            self._last_batch_key = None
            self._last_recognition_key = None

        self._refresh_detections(capture_status, detection_status)
        self._refresh_recognitions(capture_status, recognition_status)
        self._last_state = capture_status.state

    def _refresh_detections(self, capture_status: PreviewStatus, detection_status: DetectionStatus | None) -> None:
        if (
            self._detector is None
            or detection_status is None
            or capture_status.state != "running"
            or detection_status.state != "running"
        ):
            self._surface.set_detections(())
            self._last_batch_key = None
            return

        batch = self._detector.latest_batch()
        if batch is None:
            return
        if time.monotonic() - batch.completed_at > BOX_STALE_AFTER_SECONDS:
            self._surface.set_detections(())
            return

        batch_key = (batch.frame_sequence, batch.completed_at)
        if batch_key != self._last_batch_key:
            self._last_batch_key = batch_key
            self._surface.set_detections(batch.detections)

    def _refresh_recognitions(
        self,
        capture_status: PreviewStatus,
        recognition_status: RecognitionStatus | None,
    ) -> None:
        if (
            self._recognizer is None
            or recognition_status is None
            or capture_status.state != "running"
            or recognition_status.state != "running"
        ):
            self._surface.set_recognitions(())
            self._last_recognition_key = None
            return

        batch: RecognitionBatch | None = self._recognizer.latest_batch()
        if batch is None:
            return
        if time.monotonic() - batch.completed_at > BOX_STALE_AFTER_SECONDS:
            self._surface.set_recognitions(())
            return

        batch_key = (batch.frame_sequence, batch.completed_at)
        if batch_key != self._last_recognition_key:
            self._last_recognition_key = batch_key
            self._surface.set_recognitions(batch.faces)

    def _update_status(
        self,
        capture_status: PreviewStatus,
        detection_status: DetectionStatus | None,
        recognition_status: RecognitionStatus | None,
        music_status: MusicStatus | None,
    ) -> None:
        self._surface.set_status(capture_status)
        if capture_status.state == "waiting":
            self._dot.setStyleSheet("color: #f2ad4b;")
            self._title.setText(capture_status.title)
            self._metrics.setStyleSheet("")
            self._metrics.setText(capture_status.detail)
            return
        if capture_status.state != "running":
            self._dot.setStyleSheet("color: #59a9ff;")
            self._title.setText(capture_status.title)
            self._metrics.setStyleSheet("")
            self._metrics.setText(capture_status.detail)
            return

        preview_fps = f"{capture_status.measured_fps:.1f} fps" if capture_status.measured_fps > 0 else "测量中"
        size = f"{capture_status.width}×{capture_status.height}"
        if recognition_status is not None:
            if recognition_status.state == "running":
                self._dot.setStyleSheet("color: #37d783;" if recognition_status.target_present else "color: #59a9ff;")
                title = (
                    f"{self._target_name} 已识别 · {size}"
                    if recognition_status.target_present
                    else f"正在识别 {self._target_name} · {size}"
                )
                if music_status is not None and music_status.state == "error":
                    title += " · Apple Music 不可用"
                elif music_status is not None and music_status.state == "playing":
                    title += f" · 正在播放《{music_status.track}》"
                elif music_status is not None and music_status.state == "paused":
                    title += " · 音乐已暂停，宽限期内有任何人出现就会续播"
                elif music_status is not None and music_status.state == "resuming":
                    title += " · 正在继续播放刚才暂停的歌曲"
                elif music_status is not None and music_status.state == "stopping":
                    title += " · YOLO 确认无人，正在暂停音乐"
                elif music_status is not None and music_status.state == "starting":
                    title += " · 人脸已授权，正在选择音乐"
                if detection_status is not None and detection_status.state == "error":
                    title += " · YOLO 不可用"
                self._title.setText(title)
                inference = (
                    f"{recognition_status.inference_ms:.0f} ms"
                    if recognition_status.measured_fps > 0
                    else f"预热 {recognition_status.inference_ms:.0f} ms"
                )
                similarity = (
                    f"{recognition_status.best_similarity:.2f}"
                    if recognition_status.best_similarity is not None
                    else "--"
                )
                metrics = (
                    f"预览 {preview_fps}  ·  人脸 {recognition_status.provider} {inference}  ·  "
                    f"{recognition_status.face_count} 张脸  ·  最高相似度 {similarity}"
                )
                if detection_status is not None and detection_status.state == "running":
                    metrics += f"  ·  YOLO {detection_status.object_count} 个目标"
                self._metrics.setStyleSheet("")
                self._metrics.setText(metrics)
            elif recognition_status.state == "error":
                self._dot.setStyleSheet("color: #f2ad4b;")
                self._title.setText(f"实时预览 · {size}")
                self._metrics.setStyleSheet("color: #f2ad4b;")
                self._metrics.setText(f"预览 {preview_fps}  ·  人脸识别不可用：{recognition_status.detail[:62]}")
            else:
                self._dot.setStyleSheet("color: #59a9ff;")
                self._title.setText(f"实时预览 · {size}")
                self._metrics.setStyleSheet("")
                self._metrics.setText(f"预览 {preview_fps}  ·  人脸识别：{recognition_status.title}")
            return

        if detection_status is None:
            self._dot.setStyleSheet("color: #37d783;")
            self._title.setText(capture_status.title)
            self._metrics.setStyleSheet("")
            self._metrics.setText(f"{capture_status.width} × {capture_status.height}  ·  {preview_fps}")
            return

        if detection_status.state == "running":
            self._dot.setStyleSheet("color: #37d783;")
            title = f"实时检测 · {size}"
            if music_status is not None and music_status.state == "error":
                title += " · Apple Music 不可用"
            elif music_status is not None and music_status.state == "playing":
                title += f" · 正在播放《{music_status.track}》"
            elif music_status is not None and music_status.state == "paused":
                title += " · 音乐已暂停，宽限期内有任何人出现就会续播"
            self._title.setText(title)
            if detection_status.measured_fps > 0:
                inference = f"{detection_status.inference_ms:.0f} ms · {detection_status.measured_fps:.1f} fps"
            else:
                inference = f"预热 {detection_status.inference_ms:.0f} ms"
            self._metrics.setStyleSheet("")
            self._metrics.setText(
                f"预览 {preview_fps}  ·  YOLO26x {detection_status.device} {detection_status.precision}  ·  "
                f"{inference}  ·  {detection_status.object_count} 个目标"
            )
        elif detection_status.state == "error":
            self._dot.setStyleSheet("color: #f2ad4b;")
            self._title.setText(f"实时预览 · {size}")
            self._metrics.setStyleSheet("color: #f2ad4b;")
            self._metrics.setText(f"预览 {preview_fps}  ·  YOLO26x 检测不可用：{detection_status.detail[:55]}")
        else:
            self._dot.setStyleSheet("color: #37d783;")
            self._title.setText(f"实时预览 · {size}")
            self._metrics.setStyleSheet("")
            self._metrics.setText(f"预览 {preview_fps}  ·  YOLO26x：{detection_status.title}")

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._hint.setVisible(self.width() >= 1040)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        modifiers = event.modifiers()
        command = modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        if key in (Qt.Key.Key_F, Qt.Key.Key_F11):
            self._toggle_fullscreen()
        elif key == Qt.Key.Key_Escape and self.isFullScreen():
            self.showNormal()
        elif key == Qt.Key.Key_Q and (command or not modifiers):
            self.close()
        else:
            super().keyPressEvent(event)

    def shutdown(self) -> None:
        self._timer.stop()
        if self._music is not None:
            self._music.stop()
        if self._recognizer is not None:
            self._recognizer.stop()
        if self._detector is not None:
            self._detector.stop()
        self._service.stop()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shutdown()
        event.accept()
