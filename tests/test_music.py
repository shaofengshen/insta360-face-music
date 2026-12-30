from __future__ import annotations

import threading
import time
import unittest
from collections import deque
from dataclasses import dataclass, field

from insta360_preview.detection import Detection, DetectionBatch, DetectionStatus
from insta360_preview.music import (
    DEFAULT_PLAYLIST_NAME,
    DEFAULT_SESSION_GRACE,
    MusicBackend,
    MusicConfig,
    MusicPlayback,
    MusicService,
    MusicTrack,
)
from insta360_preview.recognition import RecognitionBatch


class MutableRecognizer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._batch: RecognitionBatch | None = None
        self._sequence = 0
        self.config = type("Config", (), {"target_name": "shaofeng"})()

    def set_present(self, present: bool) -> None:
        with self._lock:
            self._sequence += 1
            self._batch = RecognitionBatch(
                frame_sequence=self._sequence,
                faces=(),
                target_present=present,
                best_similarity=0.9 if present else 0.1,
                inference_ms=1.0,
                completed_at=time.monotonic(),
            )

    def latest_batch(self) -> RecognitionBatch | None:
        with self._lock:
            return self._batch


class MutableDetector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._batch: DetectionBatch | None = None
        self._status = DetectionStatus(state="running", title="YOLO26x 检测中")
        self._sequence = 0

    def set_person(self, present: bool) -> None:
        self.set_object("person", 0 if present else None)

    def set_object(self, label: str, class_id: int | None) -> None:
        with self._lock:
            self._sequence += 1
            detections = ()
            if class_id is not None:
                detections = (
                    Detection(
                        class_id=class_id,
                        label=label,
                        confidence=0.92,
                        box=(0.1, 0.1, 0.4, 0.9),
                    ),
                )
            self._batch = DetectionBatch(
                frame_sequence=self._sequence,
                detections=detections,
                inference_ms=1.0,
                completed_at=time.monotonic(),
            )
            self._status = DetectionStatus(state="running", title="YOLO26x 检测中", object_count=len(detections))

    def set_error(self) -> None:
        with self._lock:
            self._status = DetectionStatus(state="error", title="YOLO26x 检测不可用", detail="测试故障")

    def latest_batch(self) -> DetectionBatch | None:
        with self._lock:
            return self._batch

    def status(self) -> DetectionStatus:
        with self._lock:
            return self._status


@dataclass
class FakeMusicBackend:
    tracks: tuple[str, ...] = ("第一首", "第二首", "第三首")
    played: list[str] = field(default_factory=list)
    playlists: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    paused: list[str] = field(default_factory=list)
    resumed: list[str] = field(default_factory=list)
    _state: str = "stopped"
    _track_id: str = ""
    _track_name: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)
    transient_reads: deque[MusicPlayback] = field(default_factory=deque)
    switch_on_pause: tuple[str, str] | None = None

    def play_random_track(self, playlist_name: str, excluded_persistent_id: str = "") -> MusicTrack:
        with self._lock:
            if excluded_persistent_id and len(self.tracks) == 1:
                raise RuntimeError("没有其他可播放曲目")
            self.playlists.append(playlist_name)
            self.excluded.append(excluded_persistent_id)
            # Cycle deterministically. Track IDs differ on each play, matching
            # the exclusion of the track paused in the previous visit.
            track_name = self.tracks[len(self.played) % len(self.tracks)]
            self.played.append(track_name)
            self._track_id = f"track-{len(self.played)}"
            self._track_name = track_name
            self._state = "playing"
            return MusicTrack(persistent_id=self._track_id, name=track_name)

    def playback_state(self) -> MusicPlayback:
        with self._lock:
            if self.transient_reads:
                return self.transient_reads.popleft()
            return MusicPlayback(
                player_state=self._state,
                persistent_id=self._track_id,
                name=self._track_name,
            )

    def pause_if_playing(self, persistent_id: str) -> bool:
        with self._lock:
            if self.switch_on_pause is not None:
                self._track_name, self._track_id = self.switch_on_pause
                self._state = "playing"
                self.switch_on_pause = None
                return False
            if self._state == "playing" and self._track_id == persistent_id:
                self._state = "paused"
                self.paused.append(persistent_id)
                return True
            return False

    def resume_if_paused(self, persistent_id: str) -> bool:
        with self._lock:
            if self._state == "paused" and self._track_id == persistent_id:
                self._state = "playing"
                self.resumed.append(persistent_id)
                return True
            return False

    def finish_current(self) -> None:
        with self._lock:
            self._state = "stopped"

    def pause_current(self) -> None:
        with self._lock:
            self._state = "paused"

    def switch_current(self, name: str, persistent_id: str) -> None:
        """Simulate skipping to another already-playing Apple Music track."""
        with self._lock:
            self._state = "playing"
            self._track_id = persistent_id
            self._track_name = name


def wait_until(predicate: object, timeout: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return True
        time.sleep(0.01)
    return bool(predicate())  # type: ignore[operator]


class MusicServiceTests(unittest.TestCase):
    def make_service(
        self,
        recognizer: MutableRecognizer,
        detector: MutableDetector,
        backend: FakeMusicBackend,
        *,
        absence_grace: float = 0.08,
        session_grace: float = 0.30,
    ) -> MusicService:
        return MusicService(
            recognizer,  # type: ignore[arg-type]
            detector,  # type: ignore[arg-type]
            MusicConfig(
                confirm_hits=2,
                absence_grace=absence_grace,
                session_grace=session_grace,
                presence_stale_after=2.0,
                playback_check_interval=0.03,
            ),
            backend=backend,
        )

    @staticmethod
    def confirm_target(recognizer: MutableRecognizer) -> None:
        recognizer.set_present(True)
        time.sleep(0.035)
        recognizer.set_present(True)

    def start_playing(
        self,
        recognizer: MutableRecognizer,
        detector: MutableDetector,
        backend: FakeMusicBackend,
    ) -> MusicService:
        detector.set_person(True)
        service = self.make_service(recognizer, detector, backend)
        service.start()
        self.confirm_target(recognizer)
        self.assertTrue(wait_until(lambda: len(backend.played) == 1), service.status())
        return service

    def test_default_authorization_window_is_two_minutes(self) -> None:
        config = MusicConfig()
        self.assertEqual(DEFAULT_SESSION_GRACE, 120.0)
        self.assertEqual(config.session_grace, 120.0)

    def test_unmatched_faces_never_start_music(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        detector.set_person(True)
        recognizer.set_present(False)
        service = self.make_service(recognizer, detector, backend)
        service.start()
        try:
            time.sleep(0.14)
            self.assertEqual(backend.played, [])
            self.assertEqual(service.status().state, "idle")
        finally:
            service.stop()

    def test_one_isolated_face_match_does_not_authorize(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        detector.set_person(True)
        recognizer.set_present(False)
        service = self.make_service(recognizer, detector, backend)
        service.start()
        try:
            time.sleep(0.04)
            recognizer.set_present(True)
            time.sleep(0.04)
            recognizer.set_present(False)
            time.sleep(0.14)
            self.assertEqual(backend.played, [])
        finally:
            service.stop()

    def test_another_person_keeps_music_playing_after_shaofeng_leaves(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            # YOLO still sees a person; the face recognizer no longer sees the target.
            recognizer.set_present(False)
            detector.set_object("person", 0)
            time.sleep(0.20)
            self.assertEqual(backend.paused, [])
            self.assertEqual(backend.played, ["第一首"])
            self.assertEqual(service.status().state, "playing")
        finally:
            service.stop()

    def test_empty_scene_pauses_and_any_person_resumes_same_track_without_face(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            detector.set_person(False)
            self.assertTrue(wait_until(lambda: backend.paused == ["track-1"]), service.status())
            self.assertEqual(service.status().state, "paused")

            # The returning person is deliberately not shaofeng: recognizer stays false.
            detector.set_person(True)
            self.assertTrue(wait_until(lambda: backend.resumed == ["track-1"]), service.status())
            self.assertEqual(backend.played, ["第一首"])
            self.assertEqual(backend.excluded, [""])
            self.assertEqual(len(backend.playlists), 1)
            self.assertEqual(service.status().state, "playing")
        finally:
            service.stop()

    def test_non_person_object_does_not_count_as_presence(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            detector.set_object("car", 2)
            self.assertTrue(wait_until(lambda: backend.paused == ["track-1"]), service.status())
            self.assertEqual(service.status().state, "paused")
        finally:
            service.stop()

    def test_expiry_requires_shaofeng_and_selects_different_random_track(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            detector.set_person(False)
            self.assertTrue(wait_until(lambda: backend.paused == ["track-1"]), service.status())
            self.assertTrue(wait_until(lambda: service.status().state == "idle", timeout=1.2), service.status())
            self.assertIn("重新识别 shaofeng", service.status().detail)

            # A stranger appearing after expiry does not resume or start new music.
            detector.set_person(True)
            recognizer.set_present(False)
            time.sleep(0.16)
            self.assertEqual(backend.played, ["第一首"])
            self.assertEqual(backend.resumed, [])
            self.assertEqual(service.status().state, "idle")

            self.confirm_target(recognizer)
            self.assertTrue(wait_until(lambda: len(backend.played) == 2), service.status())
            self.assertEqual(backend.played, ["第一首", "第二首"])
            self.assertEqual(backend.excluded, ["", "track-1"])
            self.assertEqual(backend.resumed, [])
            self.assertEqual(backend.playlists, [DEFAULT_PLAYLIST_NAME, DEFAULT_PLAYLIST_NAME])
            self.assertEqual(service.status().state, "playing")
        finally:
            service.stop()

    def test_detector_failure_is_treated_as_no_confirmed_presence(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            detector.set_error()
            self.assertTrue(wait_until(lambda: backend.paused == ["track-1"]), service.status())
            self.assertEqual(service.status().state, "paused")
        finally:
            service.stop()

    def test_isolated_false_positives_do_not_keep_resetting_absence(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            # An empty room can produce an occasional isolated YOLO person
            # box. Alternating those false positives with empty batches used
            # to reset the grace countdown on every positive batch forever.
            deadline = time.monotonic() + 0.35
            while time.monotonic() < deadline and not backend.paused:
                detector.set_person(True)
                time.sleep(0.012)
                detector.set_person(False)
                time.sleep(0.018)

            self.assertEqual(backend.paused, ["track-1"])
            self.assertEqual(service.status().state, "paused")
        finally:
            service.stop()

    def test_consecutive_person_batches_cancel_the_pending_pause(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            detector.set_person(False)
            time.sleep(0.035)
            # A real person remains positive on the next inference batch.
            detector.set_person(True)
            time.sleep(0.012)
            detector.set_person(True)

            time.sleep(0.16)
            self.assertEqual(backend.paused, [])
            self.assertEqual(service.status().state, "playing")
        finally:
            service.stop()

    def test_transient_playback_mismatch_keeps_ownership_until_absence_pause(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            # Apple Music briefly reports a transitional state while its queue
            # settles. One such read must not make the service forget the song.
            backend.transient_reads.append(MusicPlayback(player_state="stopped"))
            time.sleep(0.07)
            self.assertEqual(service.status().state, "playing")

            detector.set_person(False)
            self.assertTrue(wait_until(lambda: backend.paused == ["track-1"]), service.status())
            self.assertEqual(service.status().state, "paused")
        finally:
            service.stop()

    def test_track_switches_remain_controlled_until_person_leaves(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            backend.switch_current("手动切换一", "user-track-1")
            self.assertTrue(wait_until(lambda: service.status().track == "手动切换一"), service.status())
            backend.switch_current("手动切换二", "user-track-2")
            self.assertTrue(wait_until(lambda: service.status().track == "手动切换二"), service.status())
            self.assertEqual(service.status().state, "playing")

            detector.set_person(False)
            self.assertTrue(wait_until(lambda: backend.paused == ["user-track-2"]), service.status())
            self.assertEqual(service.status().state, "paused")
        finally:
            service.stop()

    def test_track_switch_during_pause_attempt_pauses_the_new_track(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            backend.switch_on_pause = ("切到新歌", "user-track-new")
            detector.set_person(False)
            self.assertTrue(wait_until(lambda: backend.paused == ["user-track-new"]), service.status())
            self.assertEqual(service.status().state, "paused")
            self.assertEqual(service.status().track, "切到新歌")
        finally:
            service.stop()

    def test_manual_pause_is_not_reclaimed_while_still_authorized(self) -> None:
        recognizer = MutableRecognizer()
        detector = MutableDetector()
        backend = FakeMusicBackend()
        recognizer.set_present(False)
        service = self.start_playing(recognizer, detector, backend)
        try:
            backend.pause_current()
            self.assertTrue(wait_until(lambda: service.status().state == "finished"), service.status())
            time.sleep(0.16)
            self.assertEqual(backend.resumed, [])
            self.assertEqual(len(backend.played), 1)
        finally:
            service.stop()


if __name__ == "__main__":
    unittest.main()
