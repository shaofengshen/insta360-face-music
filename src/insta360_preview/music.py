"""Play an Apple Music track while at least one person is detected."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .detection import DetectionService

logger = logging.getLogger(__name__)

OSASCRIPT_BINARY = "/usr/bin/osascript"
DEFAULT_TRACK_NAME = "最最美好的夏天"

# Search the user's library and playlists, then ask Music to stop after this
# one track so the next item in the playlist is not played automatically.
_PLAY_TRACK_SCRIPT = r'''
on run argv
    set wantedName to item 1 of argv
    tell application "Music"
        repeat with aPlaylist in user playlists
            try
                set matches to (search aPlaylist for wantedName only names)
            on error
                set matches to {}
            end try
            repeat with aTrack in matches
                if (name of aTrack as text) is wantedName then
                    play aTrack once true
                    set trackID to (persistent ID of aTrack as text)
                    set trackName to (name of aTrack as text)
                    set trackArtist to (artist of aTrack as text)
                    return trackID & linefeed & trackName & linefeed & trackArtist
                end if
            end repeat
        end repeat
    end tell
    error "找不到 Apple Music 曲目：" & wantedName number -2700
end run
'''

_PLAYBACK_STATE_SCRIPT = r'''
tell application "Music"
    set stateText to (player state as text)
    set trackID to ""
    set trackName to ""
    try
        set trackID to (persistent ID of current track as text)
        set trackName to (name of current track as text)
    end try
    return stateText & linefeed & trackID & linefeed & trackName
end tell
'''

_PAUSE_TRACK_SCRIPT = r'''
on run argv
    set wantedID to item 1 of argv
    tell application "Music"
        if player state is not stopped and player state is not paused then
            try
                if (persistent ID of current track as text) is wantedID then
                    pause
                end if
            end try
        end if
        return player state as text
    end tell
end run
'''


@dataclass(frozen=True, slots=True)
class MusicConfig:
    track: str = DEFAULT_TRACK_NAME
    # Require two strong consecutive YOLO batches before starting playback.
    start_confidence: float = 0.35
    keep_confidence: float = 0.25
    confirm_hits: int = 2
    # Bridges brief missed detections without letting music continue after exit.
    absence_grace: float = 0.6
    command_timeout: float = 10.0
    playback_check_interval: float = 0.5


@dataclass(frozen=True, slots=True)
class MusicStatus:
    state: str
    track: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class MusicTrack:
    persistent_id: str
    name: str
    artist: str = ""


@dataclass(frozen=True, slots=True)
class MusicPlayback:
    player_state: str
    persistent_id: str = ""
    name: str = ""


class MusicControlError(RuntimeError):
    """Apple Music rejected a command or could not be reached."""


class MusicBackend(Protocol):
    def play_track(self, track_name: str) -> MusicTrack: ...

    def playback_state(self) -> MusicPlayback: ...

    def pause_if_playing(self, persistent_id: str) -> None: ...


class AppleMusicClient:
    """Control the macOS Music app through its built-in AppleScript interface."""

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    def play_track(self, track_name: str) -> MusicTrack:
        output = self._run_script(_PLAY_TRACK_SCRIPT, track_name)
        fields = output.splitlines()
        if len(fields) < 2 or not fields[0].strip() or not fields[1].strip():
            raise MusicControlError("Apple Music 返回了无法识别的播放结果")
        artist = fields[2].strip() if len(fields) > 2 else ""
        return MusicTrack(persistent_id=fields[0].strip(), name=fields[1].strip(), artist=artist)

    def playback_state(self) -> MusicPlayback:
        fields = self._run_script(_PLAYBACK_STATE_SCRIPT).splitlines()
        if not fields or not fields[0].strip():
            raise MusicControlError("Apple Music 返回了无法识别的播放状态")
        persistent_id = fields[1].strip() if len(fields) > 1 else ""
        name = fields[2].strip() if len(fields) > 2 else ""
        return MusicPlayback(
            player_state=fields[0].strip().casefold(),
            persistent_id=persistent_id,
            name=name,
        )

    def pause_if_playing(self, persistent_id: str) -> None:
        self._run_script(_PAUSE_TRACK_SCRIPT, persistent_id)

    def _run_script(self, script: str, *arguments: str) -> str:
        try:
            result = subprocess.run(
                [OSASCRIPT_BINARY, "-e", script, "--", *arguments],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MusicControlError("控制 Apple Music 超时") from exc
        except OSError as exc:
            raise MusicControlError(f"无法运行 osascript：{exc}") from exc

        if result.returncode != 0:
            raise MusicControlError(self._friendly_error(result.stderr or result.stdout, result.returncode))
        return result.stdout.strip("\r\n")

    @staticmethod
    def _friendly_error(message: str, returncode: int) -> str:
        text = " ".join(message.split())
        lowered = text.casefold()
        if "-1743" in text or "not authorized" in lowered or "未授权" in text or "不允许" in text:
            return (
                "未获授权控制 Apple Music；"
                "请在“系统设置 → 隐私与安全性 → 自动化”中允许当前终端控制 Music"
            )
        if not text:
            return f"osascript 退出码 {returncode}"
        return text.removeprefix("execution error: ").removeprefix("execution error：")[:180]


class MusicService:
    """Play the configured Apple Music track once per person's visit.

    Two confident batches start a visit, and a short absence grace prevents a
    single missed frame from pausing playback. AppleScript can take a moment to
    return, so this runs on a worker thread and never blocks camera capture or
    rendering.
    """

    def __init__(
        self,
        detector: DetectionService,
        config: MusicConfig,
        backend: MusicBackend | None = None,
    ) -> None:
        self._detector = detector
        self.config = config
        self._backend = backend or AppleMusicClient(timeout=config.command_timeout)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status = MusicStatus(state="idle", track=config.track, detail="等待人员进入镜头")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="apple-music-playback", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def status(self) -> MusicStatus:
        with self._lock:
            return self._status

    def _set_status(self, status: MusicStatus) -> None:
        with self._lock:
            self._status = status

    def _run(self) -> None:
        last_batch_key: tuple[int, float] | None = None
        present = False
        strong_hits = 0
        last_seen = 0.0
        triggered = False
        owned_track: MusicTrack | None = None
        retry_after = 0.0
        retry_delay = 0.5
        next_poll = 0.0
        current_status = MusicStatus(state="idle", track=self.config.track, detail="等待人员进入镜头")
        self._set_status(current_status)

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                batch = self._detector.latest_batch()

                if batch is not None:
                    batch_key = (batch.frame_sequence, batch.completed_at)
                    if batch_key != last_batch_key:
                        last_batch_key = batch_key
                        person_confidence = max(
                            (
                                d.confidence
                                for d in batch.detections
                                if d.class_id == 0 or d.label.casefold() == "person"
                            ),
                            default=0.0,
                        )
                        if present:
                            if person_confidence >= self.config.keep_confidence:
                                last_seen = now
                        elif person_confidence >= self.config.start_confidence:
                            strong_hits += 1
                            if strong_hits >= self.config.confirm_hits:
                                present = True
                                strong_hits = 0
                                last_seen = now
                        else:
                            strong_hits = 0

                if present and now - last_seen >= self.config.absence_grace:
                    present = False
                    strong_hits = 0
                    triggered = False
                    retry_delay = 0.5
                    retry_after = 0.0

                if not present:
                    if owned_track is not None and now >= retry_after:
                        try:
                            self._backend.pause_if_playing(owned_track.persistent_id)
                        except Exception as exc:  # noqa: BLE001 - keep the preview alive and retry the stop.
                            logger.debug("Unable to pause Apple Music", exc_info=True)
                            retry_after = now + retry_delay
                            retry_delay = min(2.0, retry_delay * 1.5)
                            current_status = MusicStatus(
                                state="error",
                                track=self.config.track,
                                detail=f"无法暂停 Apple Music：{exc}"[:180],
                            )
                            self._set_status(current_status)
                        else:
                            owned_track = None
                            retry_after = 0.0
                            retry_delay = 0.5
                    if owned_track is None and current_status.state != "idle":
                        current_status = MusicStatus(
                            state="idle",
                            track=self.config.track,
                            detail="等待人员进入镜头",
                        )
                        self._set_status(current_status)
                    self._stop_event.wait(0.01)
                    continue

                if not triggered:
                    if now >= retry_after:
                        try:
                            track = self._backend.play_track(self.config.track)
                        except Exception as exc:  # noqa: BLE001 - keep the preview alive and surface playback errors.
                            logger.debug("Unable to play Apple Music track", exc_info=True)
                            retry_after = now + retry_delay
                            retry_delay = min(2.0, retry_delay * 1.5)
                            current_status = MusicStatus(
                                state="error",
                                track=self.config.track,
                                detail=f"无法播放 Apple Music：{exc}"[:180],
                            )
                            self._set_status(current_status)
                        else:
                            owned_track = track
                            triggered = True
                            retry_after = 0.0
                            retry_delay = 0.5
                            next_poll = now + self.config.playback_check_interval
                            current_status = MusicStatus(state="playing", track=track.name)
                            self._set_status(current_status)
                elif owned_track is not None and now >= next_poll:
                    next_poll = now + self.config.playback_check_interval
                    try:
                        playback = self._backend.playback_state()
                    except Exception:  # noqa: BLE001 - a transient status query failure must not interrupt playback.
                        logger.debug("Unable to read Apple Music playback state", exc_info=True)
                    else:
                        still_ours = (
                            playback.player_state == "playing"
                            and playback.persistent_id == owned_track.persistent_id
                        )
                        if not still_ours:
                            finished_naturally = playback.player_state == "stopped"
                            owned_track = None
                            current_status = MusicStatus(
                                state="finished",
                                track=self.config.track,
                                detail=(
                                    "乐曲已播放完毕，等待人员离开"
                                    if finished_naturally
                                    else "播放已暂停或 Apple Music 已切换曲目，等待人员离开"
                                ),
                            )
                            self._set_status(current_status)

                self._stop_event.wait(0.01)
        finally:
            if owned_track is not None:
                try:
                    self._backend.pause_if_playing(owned_track.persistent_id)
                except Exception:  # noqa: BLE001 - best-effort cleanup while the app exits.
                    logger.debug("Unable to pause Apple Music during shutdown", exc_info=True)
