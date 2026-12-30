"""Play a random track from an Apple Music playlist while one person is recognized."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .recognition import RecognitionService

logger = logging.getLogger(__name__)

OSASCRIPT_BINARY = "/usr/bin/osascript"
DEFAULT_PLAYLIST_NAME = "谢霆锋 - Viva"

# Pick one enabled track from the named playlist and ask Music to stop after
# that track so the following playlist item is not played automatically.
_PLAY_RANDOM_TRACK_SCRIPT = r'''
on run argv
    set wantedPlaylist to item 1 of argv
    tell application "Music"
        set targetPlaylist to missing value
        repeat with aPlaylist in user playlists
            if (name of aPlaylist as text) is wantedPlaylist then
                set targetPlaylist to contents of aPlaylist
                exit repeat
            end if
        end repeat
        if targetPlaylist is missing value then
            error "找不到 Apple Music 歌单：" & wantedPlaylist number -2700
        end if

        set candidates to {}
        repeat with aTrack in tracks of targetPlaylist
            try
                if enabled of aTrack is true then set end of candidates to contents of aTrack
            end try
        end repeat
        set candidateCount to count of candidates
        if candidateCount is 0 then
            error "Apple Music 歌单没有可播放的曲目：" & wantedPlaylist number -2700
        end if

        set chosenTrack to item (random number from 1 to candidateCount) of candidates
        play chosenTrack once true
        set trackID to (persistent ID of chosenTrack as text)
        set trackName to (name of chosenTrack as text)
        set trackArtist to (artist of chosenTrack as text)
        return trackID & linefeed & trackName & linefeed & trackArtist
    end tell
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
    playlist: str = DEFAULT_PLAYLIST_NAME
    # Require consecutive target matches before starting playback.
    confirm_hits: int = 3
    # Bridge brief detection gaps; pause after the target has been absent this long.
    absence_grace: float = 1.5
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
    def play_random_track(self, playlist_name: str) -> MusicTrack: ...

    def playback_state(self) -> MusicPlayback: ...

    def pause_if_playing(self, persistent_id: str) -> None: ...


class AppleMusicClient:
    """Control the macOS Music app through its built-in AppleScript interface."""

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    def play_random_track(self, playlist_name: str) -> MusicTrack:
        output = self._run_script(_PLAY_RANDOM_TRACK_SCRIPT, playlist_name)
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
    """Play one random Apple Music playlist track once per target visit.

    Consecutive face matches start a visit, and an absence grace prevents one
    missed recognition sample from pausing playback. Only target matches from
    RecognitionService reach this class; generic person detection never starts
    music. AppleScript runs on a worker thread without blocking the preview.
    """

    def __init__(
        self,
        recognizer: RecognitionService,
        config: MusicConfig,
        backend: MusicBackend | None = None,
    ) -> None:
        self._recognizer = recognizer
        self.config = config
        self._backend = backend or AppleMusicClient(timeout=config.command_timeout)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status = MusicStatus(state="idle", detail="等待目标人物进入镜头")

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
        matched_hits = 0
        last_seen = 0.0
        triggered = False
        owned_track: MusicTrack | None = None
        retry_after = 0.0
        retry_delay = 0.5
        next_poll = 0.0
        current_status = MusicStatus(state="idle", detail="等待目标人物进入镜头")
        self._set_status(current_status)

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                batch = self._recognizer.latest_batch()

                if batch is not None:
                    batch_key = (batch.frame_sequence, batch.completed_at)
                    if batch_key != last_batch_key:
                        last_batch_key = batch_key
                        if present:
                            if batch.target_present:
                                last_seen = now
                        elif batch.target_present:
                            matched_hits += 1
                            if matched_hits >= self.config.confirm_hits:
                                present = True
                                matched_hits = 0
                                last_seen = now
                        else:
                            matched_hits = 0

                if present and now - last_seen >= self.config.absence_grace:
                    present = False
                    matched_hits = 0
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
                                track=owned_track.name,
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
                            detail="等待目标人物进入镜头",
                        )
                        self._set_status(current_status)
                    self._stop_event.wait(0.01)
                    continue

                if not triggered:
                    if now >= retry_after:
                        try:
                            track = self._backend.play_random_track(self.config.playlist)
                        except Exception as exc:  # noqa: BLE001 - keep the preview alive and surface playback errors.
                            logger.debug("Unable to play Apple Music track", exc_info=True)
                            retry_after = now + retry_delay
                            retry_delay = min(2.0, retry_delay * 1.5)
                            current_status = MusicStatus(
                                state="error",
                                detail=f"无法从歌单“{self.config.playlist}”随机播放：{exc}"[:180],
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
                            finished_name = owned_track.name
                            owned_track = None
                            current_status = MusicStatus(
                                state="finished",
                                track=finished_name,
                                detail=(
                                    "乐曲已播放完毕，等待目标人物离开"
                                    if finished_naturally
                                    else "播放已暂停或 Apple Music 已切换曲目，等待目标人物离开"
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
