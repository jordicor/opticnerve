"""Statues / freeze dance.

Music plays while the players dance; at a seeded random moment it stops (speaker
interrupt) and everybody must freeze. Judging works like red light, anchored at the
freeze plus the video latency: whoever moves is out and steps out of view, the music
resumes where it was cut, and the last one standing wins. With external music (a phone, a party speaker)
the pet only calls the dance and the freeze ("statues-freeze" line + freeze sound).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Tuple

from ..body import clip_duration_seconds
from ..config import Config
from ..errors import ConfigError
from ..proc import run_checked
from ..voice import elevenlabs_music
from .engine import Clock, EventLog, GameController, draw_round_timing, games_dir

DEFAULT_MIN_DANCE = 4.0
DEFAULT_MAX_DANCE = 10.0
DEFAULT_VIDEO_LATENCY = 1.0
MAX_VIDEO_LATENCY = 10.0
MIN_MUSIC_SECONDS = 3.0
# Each segment runs this much past the planned freeze, so the music never ends before it.
SEGMENT_MARGIN_SECONDS = 1.0
SEGMENT_TIMEOUT_SECONDS = 60
DEFAULT_MUSIC_PROMPT = "Cheerful, bouncy instrumental party music for kids to dance to, with a steady beat"
DEFAULT_MUSIC_SECONDS = 30.0


class MusicTrack:
    """A local audio file that can start at any offset. go2rtc cannot seek, so every dance
    cuts a WAV segment (16 kHz mono: the camera speaker is telephone band) into a private
    work folder that close() removes. The track must last at least the longest dance."""

    def __init__(self, path: Path, parent: Path, longest_dance: float):
        if not path.is_file():
            raise ConfigError(f"Music file does not exist: {path}")
        self.path = path
        self.duration = clip_duration_seconds(path)
        needed = max(MIN_MUSIC_SECONDS, longest_dance)
        if self.duration < needed:
            raise ConfigError(
                f"Music must last at least {needed:g}s (the longest dance, --max-wait); {path} lasts {self.duration:.1f}s"
            )
        self.longest_dance = longest_dance
        self.work_dir = Path(tempfile.mkdtemp(dir=parent, prefix="music-"))
        self._segments = 0

    def segment(self, offset: float, seconds: float) -> Tuple[Path, float]:
        """(WAV file, actual start) of ``seconds`` of music from ``offset``; the dance starts
        over at 0 when the rest of the track is shorter than it."""
        if not 0.0 < seconds <= self.longest_dance:
            raise ValueError(f"Dance must last within (0, {self.longest_dance:g}] seconds; got {seconds}")
        start = offset % self.duration
        if self.duration - start < seconds:
            start = 0.0
        length = min(self.duration - start, seconds + SEGMENT_MARGIN_SECONDS)
        self._segments += 1
        output = self.work_dir / f"segment-{self._segments:03d}.wav"
        run_checked(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{length:.3f}",
                "-i",
                str(self.path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            timeout=SEGMENT_TIMEOUT_SECONDS,
        )
        return output, start

    def close(self) -> None:
        # Temporary audio only; a file go2rtc still holds open must not hide the game result.
        shutil.rmtree(self.work_dir, ignore_errors=True)


class Speaker(Protocol):
    def play(self, path: Any, wait: bool = False) -> Dict[str, Any]: ...

    def interrupt(self) -> None: ...


class MusicPlayer(Protocol):
    def start(self, body: Any, seconds: float) -> Dict[str, Any]: ...

    def stop(self, body: Any) -> Dict[str, Any]: ...

    def close(self) -> None: ...


class SpeakerMusic:
    """Music through the camera speaker; each dance resumes where the last freeze cut it."""

    def __init__(self, speaker: Speaker, track: Any, *, clock: Clock = time.monotonic):
        self.speaker = speaker
        self.track = track
        self.clock = clock
        self.offset = 0.0
        self._started_at: Optional[float] = None

    def start(self, body: Any, seconds: float) -> Dict[str, Any]:
        path, start = self.track.segment(self.offset, seconds)
        self.offset = start
        self.speaker.play(path)
        self._started_at = self.clock()
        return {"music": "speaker", "offset": round(start, 3)}

    def stop(self, body: Any) -> Dict[str, Any]:
        if self._started_at is None:
            raise RuntimeError("Music stop() without start()")
        self.speaker.interrupt()
        played = self.clock() - self._started_at
        self._started_at = None
        self.offset = (self.offset + played) % self.track.duration
        body.sound("freeze")
        return {"music": "speaker", "played": round(played, 3), "next_offset": round(self.offset, 3)}

    def close(self) -> None:
        try:
            if self._started_at is not None:
                self._started_at = None
                self.speaker.interrupt()
        finally:
            self.track.close()


class ExternalMusic:
    """Music from another device: the pet only calls the dance and the freeze."""

    def start(self, body: Any, seconds: float) -> Dict[str, Any]:
        body.phrase("statues-dance")
        return {"music": "external"}

    def stop(self, body: Any) -> Dict[str, Any]:
        # Like red light, the freeze starts once the call was played, not when it was queued.
        body.phrase("statues-freeze", wait=True)
        body.sound("freeze")
        return {"music": "external"}

    def close(self) -> None:
        return None


class DryRunSpeaker:
    """Stands in for the camera speaker in dry runs: plays nothing, reports what it would do."""

    def __init__(self, events: EventLog):
        self.events = events

    def play(self, path: Any, wait: bool = False) -> Dict[str, Any]:
        return self.events.emit("action", action="music-play", audio=str(path), dry_run=True)

    def interrupt(self) -> None:
        self.events.emit("action", action="music-stop", dry_run=True)


def validate_video_latency(seconds: float) -> float:
    if not 0.0 <= seconds <= MAX_VIDEO_LATENCY:
        raise ConfigError(f"--video-latency must be within 0..{MAX_VIDEO_LATENCY:g} seconds; got {seconds}")
    return seconds


def check_music_request(config: Config, prompt: str) -> None:
    """What generated_music needs, checked before the camera is reserved for the game."""
    config.require_elevenlabs_key()
    if not prompt.strip():
        raise ConfigError("--music-prompt must be non-empty")


def generated_music(config: Config, prompt: str, seconds: float, seed: Optional[int]) -> Path:
    """An ElevenLabs Music track for the dance, cached by prompt, length and seed."""
    check_music_request(config, prompt)
    folder = games_dir() / "music"
    folder.mkdir(parents=True, exist_ok=True)
    payload = f"{prompt.strip()}|{seconds}|{seed}|{config.elevenlabs_music_model_id}|{config.elevenlabs_music_output_format}"
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    path = folder / f"music-{key}.mp3"
    if not path.is_file():
        partial = folder / f".music-{key}.part.mp3"
        elevenlabs_music(config, prompt.strip(), str(partial), seconds, True, seed)
        os.replace(partial, path)
    return path


class StatuesGame(GameController):
    game = "statues"
    intro_phrase = "statues-intro"

    def __init__(
        self,
        body: Any,
        detector: Any,
        options: Any,
        music: MusicPlayer,
        *,
        video_latency: float = DEFAULT_VIDEO_LATENCY,
        **kwargs: Any,
    ):
        validate_video_latency(video_latency)
        super().__init__(body, detector, options, **kwargs)
        self.music = music
        # Frames arriving right after the freeze still show the dance (stream delay).
        self.video_latency = video_latency

    def play_round(self, number: int) -> bool:
        timing = draw_round_timing(self.rng, self.options)
        self.wait_quiet()
        self.phase = "dance"
        started = self.music.start(self.body, timing.wait)
        dance_end = self.clock() + timing.wait
        self.emit("dance", round=number, seconds=round(timing.wait, 3), **started)
        self.sleep_until(dance_end)
        self.phase = "freeze"
        stopped = self.music.stop(self.body)
        freeze_at = self.clock()
        self.emit("freeze", round=number, video_latency=self.video_latency, **stopped)
        players, caught = self.judge_freeze(freeze_at + self.video_latency, timing.observe)
        self.apply_round(players, caught)
        if self.remaining == 0:
            self.emit("nobody_left", round=number)
            return False
        if self.remaining == 1 and len(self.setup_players) > 1:
            self.announce_winner("last-standing")
            return False
        return True

    def decided(self) -> bool:
        return self.remaining == 0 or (self.remaining == 1 and len(self.setup_players) > 1)

    def finish(self) -> None:
        if self.winner is None and self.remaining > 0:
            self.announce_winner("survived", players=self.remaining)
        super().finish()

    def cleanup(self) -> None:
        self.music.close()
