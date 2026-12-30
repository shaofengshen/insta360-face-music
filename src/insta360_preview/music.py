"""Gate Apple Music with face recognition and monitor presence with YOLO."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .detection import DetectionBatch, DetectionStatus
    from .recognition import RecognitionService

logger = logging.getLogger(__name__)

OSASCRIPT_BINARY = "/usr/bin/osascript"
DEFAULT_PLAYLIST_NAME = "谢霆锋 - Viva"
# YOLO must miss people for this long before the service confirms an empty scene.
DEFAULT_ABSENCE_GRACE = 2.0
# Authorization survives this long after the music has been paused.
DEFAULT_SESSION_GRACE = 120.0

# Pick one enabled track from the named playlist and ask Music to stop after
# that track so the following playlist item is not played automatically. The
# second argument is the track paused before a timed-out visit; it is excluded
# so re-authentication starts different music.
_PLAY_RANDOM_TRACK_SCRIPT = r'''
on run argv
    set wantedPlaylist to item 1 of argv
    set excludedID to ""
    if (count of argv) is greater than or equal to 2 then set excludedID to item 2 of argv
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
                if enabled of aTrack is true then
                    set candidateID to (persistent ID of aTrack as text)
                    if excludedID is "" or candidateID is not excludedID then set end of candidates to contents of aTrack
                end if
            end try
        end repeat
        set candidateCount to count of candidates
        if candidateCount is 0 then
            if excludedID is "" then
                error "Apple Music 歌单没有可播放的曲目：" & wantedPlaylist number -2700
            else
                error "Apple Music 歌单没有除暂停曲目外的其他可播放曲目：" & wantedPlaylist number -2700
            end if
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
        if player state is playing then
            try
                if (persistent ID of current track as text) is wantedID then
                    pause
                    return "paused"
                end if
            end try
        end if
        return "not-paused"
    end tell
end run
'''

_RESUME_TRACK_SCRIPT = r'''
on run argv
    set wantedID to item 1 of argv
    tell application "Music"
        if player state is paused then
            try
                if (persistent ID of current track as text) is wantedID then
                    play
                    return "resumed"
                end if
            end try
        end if
        return "not-resumed"
    end tell
end run
'''


@dataclass(frozen=True, slots=True)
class MusicConfig:
    playlist: str = DEFAULT_PLAYLIST_NAME
    # Consecutive fresh face matches needed for initial or renewed authorization.
    confirm_hits: int = 3
    # YOLO must report no people continuously for this long before pausing.
    absence_grace: float = DEFAULT_ABSENCE_GRACE
    # Once paused, any person may resume for this long. Afterward shaofeng must
    # authenticate again and a different playlist track is chosen.
    session_grace: float = DEFAULT_SESSION_GRACE
    # A stopped/errored detector is not allowed to keep music playing forever.
    presence_stale_after: float = 5.0
    # A positive batch followed by another positive batch confirms that a
    # person is really there. Without this, one spurious false positive every
    # couple of frames keeps resetting the absence countdown forever.
    presence_confirm_batches: int = 2
    # Apple Music can briefly report a transitional state while buffering.
    # Keep ownership until a mismatch is seen on consecutive polls.
    playback_mismatch_polls: int = 2
    command_timeout: float = 10.0
    playback_check_interval: float = 0.5

    def __post_init__(self) -> None:
        if self.confirm_hits <= 0:
            raise ValueError("确认进入所需的连续命中次数必须大于 0")
        if self.absence_grace <= 0 or self.session_grace <= 0:
            raise ValueError("离开确认时间和授权保留时间必须大于 0")
        if self.presence_confirm_batches <= 0:
            raise ValueError("确认有人所需的连续批次数必须大于 0")
        if self.playback_mismatch_polls <= 0:
            raise ValueError("确认播放权丢失所需的连续轮询次数必须大于 0")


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
    def play_random_track(self, playlist_name: str, excluded_persistent_id: str = "") -> MusicTrack: ...

    def playback_state(self) -> MusicPlayback: ...

    def pause_if_playing(self, persistent_id: str) -> bool: ...

    def resume_if_paused(self, persistent_id: str) -> bool: ...


class PresenceSource(Protocol):
    def latest_batch(self) -> DetectionBatch | None: ...

    def status(self) -> DetectionStatus: ...


class AppleMusicClient:
    """Control the macOS Music app through its built-in AppleScript interface."""

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    def play_random_track(self, playlist_name: str, excluded_persistent_id: str = "") -> MusicTrack:
        output = self._run_script(_PLAY_RANDOM_TRACK_SCRIPT, playlist_name, excluded_persistent_id)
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

    def pause_if_playing(self, persistent_id: str) -> bool:
        return self._run_script(_PAUSE_TRACK_SCRIPT, persistent_id) == "paused"

    def resume_if_paused(self, persistent_id: str) -> bool:
        return self._run_script(_RESUME_TRACK_SCRIPT, persistent_id) == "resumed"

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


class _Phase(Enum):
    WAITING = "waiting"
    STARTING = "starting"
    PLAYING = "playing"
    STOPPING = "stopping"
    GRACE = "grace"
    RESUMING = "resuming"
    FINISHED = "finished"


class MusicService:
    """Run the face-key, presence-monitor, two-minute authorization state machine.

    Face matches authorize entry. While authorized, YOLO's whether-any-person
    result controls playback: an empty scene pauses the owned track, and any
    person appearing during the grace period resumes that same track without
    another face match. Expiry revokes authorization. Only a new shaofeng match
    may then select a different random playlist track.
    """

    def __init__(
        self,
        recognizer: RecognitionService,
        detector: PresenceSource,
        config: MusicConfig,
        backend: MusicBackend | None = None,
    ) -> None:
        self._recognizer = recognizer
        self._detector = detector
        self.config = config
        self._backend = backend or AppleMusicClient(timeout=config.command_timeout)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status = self._waiting_status(renewed=False)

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

    def _waiting_status(self, *, renewed: bool) -> MusicStatus:
        target = self._recognizer.config.target_name.strip() or "目标人物"
        if renewed:
            detail = f"已超过 {self.config.session_grace:g} 秒，需要重新识别 {target} 才能播放"
        else:
            detail = f"等待 {target} 完成人脸识别"
        return MusicStatus(state="idle", detail=detail)

    def _presence_evidence(self, now: float) -> tuple[bool, tuple[int, float] | None]:
        """Return the newest raw presence result and its batch identity."""
        batch = self._detector.latest_batch()
        if batch is None or self._detector.status().state != "running":
            return False, None
        if now - batch.completed_at > self.config.presence_stale_after:
            return False, None
        return batch.person_present, (batch.frame_sequence, batch.completed_at)

    def _run(self) -> None:
        last_recognition_key: tuple[int, float] | None = None
        matched_hits = 0
        phase = _Phase.WAITING
        owned_track: MusicTrack | None = None
        excluded_track_id = ""
        paused_by_service = False
        absence_started_at: float | None = None
        paused_at: float | None = None
        last_presence_key: tuple[int, float] | None = None
        positive_run = 0
        playback_mismatches = 0
        retry_after = 0.0
        retry_delay = 0.5
        next_poll = 0.0
        current_status = self._waiting_status(renewed=False)
        self._set_status(current_status)

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                raw_person_present, presence_key = self._presence_evidence(now)
                if raw_person_present:
                    if presence_key is None or presence_key != last_presence_key:
                        positive_run = min(positive_run + 1, self.config.presence_confirm_batches)
                    last_presence_key = presence_key
                else:
                    positive_run = 0
                    last_presence_key = None

                # While waiting to pause, an isolated positive batch is not
                # enough to erase evidence of an empty scene. Require another
                # positive batch before treating the person as still present.
                # This tolerates occasional YOLO false positives while a real
                # person (positive on consecutive inference batches) cancels
                # the pending pause almost immediately.
                confirming_absence = absence_started_at is not None and phase in (_Phase.PLAYING, _Phase.STOPPING)
                confirmed_presence = positive_run >= self.config.presence_confirm_batches
                person_present = raw_person_present and (not confirming_absence or confirmed_presence)

                batch = self._recognizer.latest_batch()
                if batch is not None:
                    recognition_key = (batch.frame_sequence, batch.completed_at)
                    if recognition_key != last_recognition_key:
                        last_recognition_key = recognition_key
                        if phase is _Phase.WAITING:
                            if batch.target_present:
                                matched_hits = min(matched_hits + 1, self.config.confirm_hits)
                            else:
                                matched_hits = 0

                if phase is _Phase.WAITING:
                    # YOLO must be live and see a person as well. This avoids
                    # releasing music while its presence monitor is unavailable.
                    recognition_is_fresh = (
                        batch is not None
                        and now - batch.completed_at <= self.config.presence_stale_after
                    )
                    if matched_hits >= self.config.confirm_hits and person_present and recognition_is_fresh:
                        phase = _Phase.STARTING
                        owned_track = None
                        paused_by_service = False
                        absence_started_at = None
                        paused_at = None
                        positive_run = self.config.presence_confirm_batches
                        playback_mismatches = 0
                        retry_after = 0.0
                        retry_delay = 0.5
                        matched_hits = 0
                        current_status = MusicStatus(
                            state="starting",
                            detail=f"已识别 {self._recognizer.config.target_name}，正在从歌单随机选择音乐",
                        )
                        self._set_status(current_status)

                if phase is not _Phase.WAITING:
                    if person_present:
                        absence_started_at = None
                        if phase is _Phase.STOPPING:
                            phase = _Phase.PLAYING
                            current_status = MusicStatus(state="playing", track=owned_track.name if owned_track else "")
                            self._set_status(current_status)
                        elif phase is _Phase.GRACE:
                            phase = _Phase.RESUMING
                            retry_after = 0.0
                            retry_delay = 0.5
                            current_status = MusicStatus(
                                state="resuming",
                                track=owned_track.name if owned_track else "",
                                detail="检测到有人，正在继续播放刚才暂停的歌曲",
                            )
                            self._set_status(current_status)
                    else:
                        if absence_started_at is None:
                            absence_started_at = now
                        absence_elapsed = now - absence_started_at
                        if phase is _Phase.PLAYING and absence_elapsed >= self.config.absence_grace:
                            phase = _Phase.STOPPING
                            retry_after = 0.0
                            retry_delay = 0.5
                            current_status = MusicStatus(
                                state="stopping",
                                track=owned_track.name if owned_track else "",
                                detail="YOLO 未检测到人，正在暂停音乐",
                            )
                            self._set_status(current_status)

                    # With no owned playing track there is nothing to pause. Treat
                    # confirmed absence as the start of the lockout window so a
                    # failed start or an already-finished song still expires.
                    if (
                        not person_present
                        and phase in (_Phase.STARTING, _Phase.FINISHED)
                        and absence_started_at is not None
                        and now - absence_started_at >= self.config.absence_grace
                        and paused_at is None
                    ):
                        paused_at = absence_started_at + self.config.absence_grace

                    # A person who returned before the deadline keeps the session
                    # alive while resume is retried. Expiry applies to an empty scene.
                    if (
                        not person_present
                        and paused_at is not None
                        and now - paused_at >= self.config.session_grace
                        and (
                            paused_by_service
                            or phase in (_Phase.STARTING, _Phase.FINISHED, _Phase.GRACE)
                        )
                    ):
                        if owned_track is not None and paused_by_service:
                            excluded_track_id = owned_track.persistent_id
                        elif not (phase is _Phase.STARTING and excluded_track_id):
                            excluded_track_id = ""
                        phase = _Phase.WAITING
                        owned_track = None
                        paused_by_service = False
                        absence_started_at = None
                        paused_at = None
                        matched_hits = 0
                        retry_after = 0.0
                        retry_delay = 0.5
                        current_status = self._waiting_status(renewed=True)
                        self._set_status(current_status)

                if phase is _Phase.STARTING and person_present and now >= retry_after:
                    try:
                        track = self._backend.play_random_track(self.config.playlist, excluded_track_id)
                    except Exception as exc:  # noqa: BLE001 - keep the preview alive and retry.
                        logger.debug("Unable to play a random Apple Music track", exc_info=True)
                        retry_after = now + retry_delay
                        retry_delay = min(2.0, retry_delay * 1.5)
                        current_status = MusicStatus(
                            state="error",
                            detail=f"无法从歌单“{self.config.playlist}”随机播放：{exc}"[:180],
                        )
                        self._set_status(current_status)
                    else:
                        owned_track = track
                        excluded_track_id = ""
                        paused_by_service = False
                        paused_at = None
                        absence_started_at = None
                        positive_run = self.config.presence_confirm_batches
                        playback_mismatches = 0
                        retry_after = 0.0
                        retry_delay = 0.5
                        next_poll = now + self.config.playback_check_interval
                        phase = _Phase.PLAYING
                        current_status = MusicStatus(state="playing", track=track.name)
                        self._set_status(current_status)

                elif phase is _Phase.PLAYING and owned_track is not None and now >= next_poll:
                    next_poll = now + self.config.playback_check_interval
                    try:
                        playback = self._backend.playback_state()
                    except Exception:  # noqa: BLE001 - a transient query failure must not interrupt playback.
                        logger.debug("Unable to read Apple Music playback state", exc_info=True)
                    else:
                        if playback.player_state == "playing" and playback.persistent_id:
                            playback_mismatches = 0
                            if playback.persistent_id != owned_track.persistent_id:
                                # The user skipped or selected another track while
                                # this visit is still authorized. Follow the new
                                # current track so leaving the room pauses what
                                # is actually playing instead of orphaned music.
                                owned_track = MusicTrack(
                                    persistent_id=playback.persistent_id,
                                    name=playback.name.strip() or playback.name,
                                )
                            if current_status.state != "playing" or current_status.track != owned_track.name:
                                current_status = MusicStatus(state="playing", track=owned_track.name)
                                self._set_status(current_status)
                        else:
                            playback_mismatches += 1
                            # Ignore a transitional read (for example while
                            # Apple Music buffers); retain ownership until the
                            # mismatch repeats so an empty-scene pause can act.
                            if playback_mismatches >= self.config.playback_mismatch_polls:
                                finished_name = owned_track.name
                                finished_naturally = playback.player_state == "stopped"
                                owned_track = None
                                paused_by_service = False
                                paused_at = None
                                phase = _Phase.FINISHED
                                current_status = MusicStatus(
                                    state="finished",
                                    track=finished_name,
                                    detail=(
                                        "音乐已播放完毕，等待画面无人后结束本轮授权"
                                        if finished_naturally
                                        else "播放已被暂停或切换，等待画面无人后结束本轮授权"
                                    ),
                                )
                                self._set_status(current_status)

                elif phase is _Phase.STOPPING and owned_track is not None and not person_present and now >= retry_after:
                    try:
                        did_pause = self._backend.pause_if_playing(owned_track.persistent_id)
                    except Exception as exc:  # noqa: BLE001 - keep retrying instead of losing control.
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
                        if did_pause:
                            paused_by_service = True
                            # STOPPING can also be reached after an ambiguous resume
                            # failure; preserve the original grace start in that case.
                            if paused_at is None:
                                paused_at = now
                            phase = _Phase.GRACE
                            retry_after = 0.0
                            retry_delay = 0.5
                            current_status = MusicStatus(
                                state="paused",
                                track=owned_track.name,
                                detail=(
                                    f"画面中无人；{self.config.session_grace:g} 秒内重新检测到任何人都会继续播放，"
                                    f"超时后需重新识别 {self._recognizer.config.target_name}"
                                ),
                            )
                            self._set_status(current_status)
                        else:
                            try:
                                playback = self._backend.playback_state()
                            except Exception as exc:  # noqa: BLE001 - verify before dropping control.
                                logger.debug("Unable to verify Apple Music while pausing", exc_info=True)
                                retry_after = now + retry_delay
                                retry_delay = min(2.0, retry_delay * 1.5)
                                current_status = MusicStatus(
                                    state="error",
                                    track=owned_track.name,
                                    detail=f"无法确认 Apple Music 播放状态：{exc}"[:180],
                                )
                                self._set_status(current_status)
                            else:
                                switched_while_stopping = (
                                    playback.player_state == "playing"
                                    and playback.persistent_id
                                    and playback.persistent_id != owned_track.persistent_id
                                )
                                if switched_while_stopping:
                                    owned_track = MusicTrack(
                                        persistent_id=playback.persistent_id,
                                        name=playback.name.strip() or playback.name,
                                    )
                                    retry_after = 0.0
                                    retry_delay = 0.5
                                    current_status = MusicStatus(
                                        state="stopping",
                                        track=owned_track.name,
                                        detail="播放曲目已切换，继续暂停当前歌曲",
                                    )
                                    self._set_status(current_status)
                                elif playback.player_state == "playing" and playback.persistent_id == owned_track.persistent_id:
                                    # The pause command returned before Music
                                    # reflected it. Keep ownership and retry.
                                    retry_after = now + retry_delay
                                    retry_delay = min(2.0, retry_delay * 1.5)
                                    current_status = MusicStatus(
                                        state="error",
                                        track=owned_track.name,
                                        detail="Apple Music 尚未暂停，稍后重试",
                                    )
                                    self._set_status(current_status)
                                else:
                                    finished_name = owned_track.name
                                    owned_track = None
                                    paused_by_service = False
                                    phase = _Phase.FINISHED
                                    if paused_at is None:
                                        paused_at = now
                                    retry_after = 0.0
                                    retry_delay = 0.5
                                    current_status = MusicStatus(
                                        state="finished",
                                        track=finished_name,
                                        detail="曲目已结束或已由用户控制，等待画面无人后结束本轮授权",
                                    )
                                    self._set_status(current_status)

                elif phase is _Phase.RESUMING and owned_track is not None:
                    if not person_present:
                        # A prior resume command may have timed out after Music
                        # acted on it. Establish the real playback state before
                        # deciding whether to pause again or keep the session paused.
                        try:
                            playback = self._backend.playback_state()
                        except Exception:  # noqa: BLE001 - resolve it on a later poll.
                            logger.debug("Unable to verify Apple Music after a return", exc_info=True)
                        else:
                            if playback.player_state == "playing" and playback.persistent_id == owned_track.persistent_id:
                                phase = _Phase.STOPPING
                                retry_after = 0.0
                            elif playback.player_state == "paused" and playback.persistent_id == owned_track.persistent_id:
                                phase = _Phase.GRACE
                            else:
                                owned_track = None
                                paused_by_service = False
                                paused_at = None
                                phase = _Phase.FINISHED
                    elif now >= retry_after:
                        try:
                            resumed = self._backend.resume_if_paused(owned_track.persistent_id)
                            playback = None if resumed else self._backend.playback_state()
                        except Exception as exc:  # noqa: BLE001 - retry while the person is present.
                            logger.debug("Unable to resume Apple Music track", exc_info=True)
                            retry_after = now + retry_delay
                            retry_delay = min(2.0, retry_delay * 1.5)
                            current_status = MusicStatus(
                                state="error",
                                track=owned_track.name,
                                detail=f"无法继续 Apple Music 曲目：{exc}"[:180],
                            )
                            self._set_status(current_status)
                        else:
                            if resumed or (
                                playback is not None
                                and playback.player_state == "playing"
                                and playback.persistent_id == owned_track.persistent_id
                            ):
                                paused_by_service = False
                                paused_at = None
                                positive_run = self.config.presence_confirm_batches
                                playback_mismatches = 0
                                retry_after = 0.0
                                retry_delay = 0.5
                                next_poll = now + self.config.playback_check_interval
                                phase = _Phase.PLAYING
                                current_status = MusicStatus(state="playing", track=owned_track.name)
                                self._set_status(current_status)
                            elif (
                                playback is not None
                                and playback.player_state == "paused"
                                and playback.persistent_id == owned_track.persistent_id
                            ):
                                retry_after = now + retry_delay
                                retry_delay = min(2.0, retry_delay * 1.5)
                                current_status = MusicStatus(
                                    state="error",
                                    track=owned_track.name,
                                    detail="Apple Music 尚未恢复播放，稍后重试",
                                )
                                self._set_status(current_status)
                            else:
                                finished_name = owned_track.name
                                owned_track = None
                                paused_by_service = False
                                paused_at = None
                                phase = _Phase.FINISHED
                                retry_after = 0.0
                                retry_delay = 0.5
                                current_status = MusicStatus(
                                    state="finished",
                                    track=finished_name,
                                    detail="播放已暂停或 Apple Music 已切换曲目，等待画面无人后结束本轮授权",
                                )
                                self._set_status(current_status)

                self._stop_event.wait(0.01)
        finally:
            if owned_track is not None:
                try:
                    self._backend.pause_if_playing(owned_track.persistent_id)
                except Exception:  # noqa: BLE001 - best-effort cleanup while the app exits.
                    logger.debug("Unable to pause Apple Music during shutdown", exc_info=True)
