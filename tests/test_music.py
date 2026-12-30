from __future__ import annotations

import threading
import time
import unittest

from insta360_preview.music import (
    DEFAULT_PLAYLIST_NAME,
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


class FakeMusicBackend:
    def __init__(self, tracks: tuple[str, ...] = ("第一首", "第二首")) -> None:
        self._lock = threading.Lock()
        self._tracks = tracks
        self.playlists: list[str] = []
        self.played: list[str] = []
        self.paused: list[str] = []
        self._state = "stopped"
        self._track_id = ""
        self.played_event = threading.Event()
        self.paused_event = threading.Event()

    def play_random_track(self, playlist_name: str) -> MusicTrack:
        with self._lock:
            self.playlists.append(playlist_name)
            # Cycle deterministically so tests can verify that a new visit asks
            # the backend to choose again instead of reusing its earlier track.
            track_name = self._tracks[(len(self.played)) % len(self._tracks)]
            self.played.append(track_name)
            self._track_id = f"track-{len(self.played)}"
            self._state = "playing"
            self.played_event.set()
            return MusicTrack(persistent_id=self._track_id, name=track_name)

    def playback_state(self) -> MusicPlayback:
        with self._lock:
            return MusicPlayback(player_state=self._state, persistent_id=self._track_id)

    def pause_if_playing(self, persistent_id: str) -> None:
        with self._lock:
            if self._state == "playing" and self._track_id == persistent_id:
                self._state = "paused"
                self.paused.append(persistent_id)
                self.paused_event.set()


def wait_until(predicate: object, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return True
        time.sleep(0.01)
    return bool(predicate())  # type: ignore[operator]


class MusicServiceTests(unittest.TestCase):
    def make_service(self, recognizer: MutableRecognizer, backend: FakeMusicBackend) -> MusicService:
        return MusicService(
            recognizer,  # type: ignore[arg-type]
            MusicConfig(confirm_hits=2, absence_grace=0.08, playback_check_interval=0.03),
            backend=backend,
        )

    def test_unmatched_faces_never_start_music(self) -> None:
        recognizer = MutableRecognizer()
        recognizer.set_present(False)
        backend = FakeMusicBackend()
        service = self.make_service(recognizer, backend)
        service.start()
        try:
            time.sleep(0.12)
            self.assertEqual(backend.played, [])
            self.assertEqual(service.status().state, "idle")
        finally:
            service.stop()

    def test_one_isolated_match_does_not_start_music(self) -> None:
        recognizer = MutableRecognizer()
        recognizer.set_present(False)
        backend = FakeMusicBackend()
        service = self.make_service(recognizer, backend)
        service.start()
        try:
            time.sleep(0.04)
            recognizer.set_present(True)
            time.sleep(0.04)
            recognizer.set_present(False)
            time.sleep(0.12)
            self.assertEqual(backend.played, [])
        finally:
            service.stop()

    def test_confirmed_target_plays_random_track_once_and_rearms_on_next_visit(self) -> None:
        recognizer = MutableRecognizer()
        recognizer.set_present(False)
        backend = FakeMusicBackend()
        service = self.make_service(recognizer, backend)
        service.start()
        try:
            recognizer.set_present(True)
            time.sleep(0.04)
            recognizer.set_present(True)
            self.assertTrue(backend.played_event.wait(0.6))
            self.assertEqual(len(backend.played), 1)

            # Remaining present beyond the grace period must not pause or replay.
            for _ in range(8):
                time.sleep(0.02)
                recognizer.set_present(True)
            self.assertFalse(backend.paused_event.is_set())
            self.assertEqual(len(backend.played), 1)
            self.assertEqual(service.status().state, "playing")

            recognizer.set_present(False)
            self.assertTrue(backend.paused_event.wait(0.6))
            self.assertEqual(backend.paused, ["track-1"])

            recognizer.set_present(True)
            time.sleep(0.04)
            recognizer.set_present(True)
            self.assertTrue(wait_until(lambda: len(backend.played) == 2))
            self.assertEqual(backend.played, ["第一首", "第二首"])
            self.assertEqual(backend.playlists, [DEFAULT_PLAYLIST_NAME, DEFAULT_PLAYLIST_NAME])
        finally:
            service.stop()


if __name__ == "__main__":
    unittest.main()
