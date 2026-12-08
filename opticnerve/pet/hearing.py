"""What the pet makes of sound beyond events: levels over time, the style of a voice, kept clips.

SoundLevels   the room's noise floor and its loudest moments in the last minute, ten minutes
              and hour (dBFS), for the inner mind ("the house is quiet", "something banged").
voice_style   whether an utterance is whispered: whispers have no pitch (few voiced frames,
              by autocorrelation) and a noise-like spectrum (high spectral flatness). Rules on
              8-16 kHz audio, no model. The conversation answers a whisper softly.
SoundClips    loud noises kept as short WAV clips (only with live --keep-sounds, asked for by
              the owner: "did anything odd happen tonight? play me the sounds"), a few seconds
              before and after each one, in <bridge home>/house/sounds/, for KEEP_DAYS days.
ClipKeeper    saves those clips from the audio ring buffer when a loud_noise event arrives,
              never while a conversation is open (conversations are not recorded).
"""

from __future__ import annotations

import io
import json
import math
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from ..config import parse_instant
from ..errors import ConfigError
from ..files import write_atomic
from ..launcher import cli_name

SILENCE_DB = -90.0
# Levels: the loudest chunk of each bucket, kept for an hour.
LEVEL_BUCKET_SECONDS = 10.0
LEVEL_KEEP_SECONDS = 3600.0
LEVEL_WINDOWS = (("1m", 60.0), ("10m", 600.0), ("1h", 3600.0))
# Voice style: 32 ms frames with half overlap; pitch between 70 and 400 Hz.
STYLE_FRAME_SECONDS = 0.032
STYLE_MIN_ACTIVE_SECONDS = 0.3
# An utterance stands this far above the window's quietest frames (its noise floor), or it is no voice.
STYLE_MIN_RANGE_DB = 12.0
STYLE_ACTIVE_ABOVE_FLOOR_DB = 8.0
VOICED_CORRELATION = 0.5
FLATNESS_BAND_HZ = (300.0, 3400.0)
# Whispered: almost no voiced frames and a flat spectrum (voiced speech is about 0.01-0.05, a whisper 0.15+).
WHISPER_MAX_VOICED = 0.25
WHISPER_MIN_FLATNESS = 0.15
# Clips: seconds kept before and after the noise (the audio ring keeps 10 s).
CLIP_PRE_SECONDS = 4.0
CLIP_POST_SECONDS = 4.0
SOUNDS_DIR = "sounds"
SOUNDS_INDEX = "heard.jsonl"
KEEP_DAYS = 7
MAX_CLIPS = 200


def db(rms: float) -> float:
    """dBFS of an RMS level (0..1)."""
    return SILENCE_DB if rms <= 10 ** (SILENCE_DB / 20.0) else 20.0 * math.log10(rms)


# ---------------------------------------------------------------------------
# Levels


class SoundLevels:
    """Rolling sound levels fed by the hearing sense (any thread); summary() for the inner mind."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: Deque[Tuple[int, float]] = deque()
        self._floor: Optional[float] = None

    def add(self, ts: float, rms: float, floor: float) -> None:
        bucket = int(ts // LEVEL_BUCKET_SECONDS)
        with self._lock:
            self._floor = floor
            if self._buckets and self._buckets[-1][0] == bucket:
                self._buckets[-1] = (bucket, max(self._buckets[-1][1], rms))
            else:
                self._buckets.append((bucket, rms))
            oldest = int((ts - LEVEL_KEEP_SECONDS) // LEVEL_BUCKET_SECONDS)
            while self._buckets and self._buckets[0][0] < oldest:
                self._buckets.popleft()

    def summary(self) -> Optional[Dict[str, Any]]:
        """{"floor_db": .., "peak_db": {"1m": .., "10m": .., "1h": ..}} (whole dB; None in a window
        with nothing heard), or None before the first sound."""
        now = self._clock()
        with self._lock:
            if self._floor is None:
                return None
            buckets = list(self._buckets)
            floor = self._floor
        peaks: Dict[str, Optional[int]] = {}
        for name, seconds in LEVEL_WINDOWS:
            since = int((now - seconds) // LEVEL_BUCKET_SECONDS)
            levels = [rms for bucket, rms in buckets if bucket > since]
            peaks[name] = round(db(max(levels))) if levels else None
        return {"floor_db": round(db(floor)), "peak_db": peaks}


# ---------------------------------------------------------------------------
# Voice style


@dataclass(frozen=True)
class VoiceStyle:
    level_db: float
    voiced: float
    flatness: float
    whisper: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            "level_db": round(self.level_db, 1),
            "voiced": round(self.voiced, 2),
            "flatness": round(self.flatness, 3),
            "whisper": self.whisper,
        }


def _numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        from ..proc import uv_sync_hint

        raise ConfigError(f"Voice style needs numpy. Install: {uv_sync_hint('vision')}") from exc
    return np


def voice_style(pcm: bytes, sample_rate: int) -> Optional[VoiceStyle]:
    """How the voice in ``pcm`` (mono s16le) sounds, or None when there is no voice in it."""
    np = _numpy()
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float64) / 32768.0
    frame = int(STYLE_FRAME_SECONDS * sample_rate)
    hop = frame // 2
    if len(samples) < frame:
        return None
    count = (len(samples) - frame) // hop + 1
    index = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    frames = samples[index]
    levels = 20.0 * np.log10(np.maximum(np.sqrt((frames**2).mean(axis=1)), 10 ** (SILENCE_DB / 20.0)))
    floor = float(np.percentile(levels, 10))
    if float(levels.max()) - floor < STYLE_MIN_RANGE_DB:
        return None
    active = levels >= floor + STYLE_ACTIVE_ABOVE_FLOOR_DB
    if active.sum() * hop / sample_rate < STYLE_MIN_ACTIVE_SECONDS:
        return None
    windowed = frames[active] * np.hanning(frame)[None, :]
    size = 1 << int(math.ceil(math.log2(2 * frame)))
    spectrum = np.abs(np.fft.rfft(windowed, n=size, axis=1)) ** 2
    correlation = np.fft.irfft(spectrum, n=size, axis=1)[:, :frame]
    correlation = correlation / np.maximum(correlation[:, :1], 1e-12)
    low, high = int(sample_rate / 400.0), min(frame - 1, int(sample_rate / 70.0))
    voiced = float((correlation[:, low : high + 1].max(axis=1) > VOICED_CORRELATION).mean())
    freqs = np.fft.rfftfreq(size, 1.0 / sample_rate)
    band = spectrum[:, (freqs >= FLATNESS_BAND_HZ[0]) & (freqs <= FLATNESS_BAND_HZ[1])] + 1e-12
    flatness = float(np.median(np.exp(np.log(band).mean(axis=1)) / band.mean(axis=1)))
    return VoiceStyle(
        level_db=float(np.percentile(levels[active], 90)),
        voiced=voiced,
        flatness=flatness,
        whisper=voiced < WHISPER_MAX_VOICED and flatness >= WHISPER_MIN_FLATNESS,
    )


# ---------------------------------------------------------------------------
# Clips


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def utc_now() -> datetime:
    """The real time, which decides how old a kept clip is."""
    return datetime.now(timezone.utc)


class SoundClips:
    """The kept clips and their index (heard.jsonl, oldest first). Thread-safe within one process."""

    def __init__(self, camera: str):
        from ..mind.house import house_dir

        self.folder = house_dir(camera) / SOUNDS_DIR
        self._lock = threading.Lock()

    def _read(self) -> List[Dict[str, Any]]:
        path = self.folder / SOUNDS_INDEX
        if not path.exists():
            return []
        entries = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Invalid {path} line {number}: {exc}. Run: {cli_name()} heard clear --yes") from exc
        return entries

    def _write(self, entries: List[Dict[str, Any]]) -> None:
        text = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
        write_atomic(self.folder / SOUNDS_INDEX, text.encode("utf-8"))

    def keep(self, kind: str, pcm: bytes, sample_rate: int, *, at: datetime, details: Dict[str, Any]) -> Dict[str, Any]:
        """Store one clip; clips older than KEEP_DAYS (and beyond MAX_CLIPS) go. ``at`` is the camera's time
        (Config.now); the id is the same moment in UTC, which never repeats when the clocks go back."""
        clip_id = at.astimezone(timezone.utc).strftime("%Y%m%d-%H%M%S")
        name = f"{clip_id}-{kind}.wav"
        entry = {
            "id": clip_id,
            "at": at.isoformat(timespec="seconds"),
            "kind": kind,
            "file": name,
            "seconds": round(len(pcm) / 2 / sample_rate, 1),
            **details,
        }
        with self._lock:
            write_atomic(self.folder / name, wav_bytes(pcm, sample_rate))
            entries = [old for old in self._read() if old["id"] != clip_id] + [entry]
            self._write(self._expire_locked(entries, at))
        return entry

    def _current(self, entries: List[Dict[str, Any]], now: datetime) -> List[Dict[str, Any]]:
        """The clips younger than KEEP_DAYS, at most MAX_CLIPS."""
        oldest = now - timedelta(days=KEEP_DAYS)
        return [old for old in entries if self._at(old) >= oldest][-MAX_CLIPS:]

    def _expire_locked(self, entries: List[Dict[str, Any]], now: datetime) -> List[Dict[str, Any]]:
        """The current clips; the files of the others go."""
        kept = self._current(entries, now)
        for gone in entries:
            if gone not in kept:
                (self.folder / gone["file"]).unlink(missing_ok=True)
        return kept

    def expire(self) -> None:
        """Erase the clips past KEEP_DAYS. Only the process that keeps clips calls it ('live', which owns the
        camera): a reader in another process ('heard list') never rewrites the index under it."""
        with self._lock:
            stored = self._read()
            entries = self._expire_locked(stored, utc_now())
            if len(entries) != len(stored):
                self._write(entries)

    def entries(self, since: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """The kept clips, oldest first, read only. A clip past KEEP_DAYS is never listed or played, even before
        'live' erases it (expire)."""
        with self._lock:
            entries = self._current(self._read(), utc_now())
        if since is not None:
            entries = [entry for entry in entries if self._at(entry) >= since]
        return entries

    def _at(self, entry: Dict[str, Any]) -> datetime:
        return parse_instant(entry["at"], self.folder / SOUNDS_INDEX)

    def get(self, clip_id: str) -> Dict[str, Any]:
        for entry in self.entries():
            if entry["id"] == clip_id:
                return entry
        raise ConfigError(f"No kept sound {clip_id!r}; see: {cli_name()} heard list")

    def path(self, entry: Dict[str, Any]) -> Path:
        return self.folder / entry["file"]

    def pcm(self, entry: Dict[str, Any]) -> Tuple[bytes, int]:
        """The clip's samples (mono s16le) and rate."""
        with wave.open(str(self.path(entry)), "rb") as handle:
            if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                raise RuntimeError(f"{self.path(entry)} is not a mono 16-bit clip")
            return handle.readframes(handle.getnframes()), handle.getframerate()

    def clear(self) -> int:
        with self._lock:
            files = list(self.folder.glob("????????-??????-*.wav"))
            for path in files:
                path.unlink()
            (self.folder / SOUNDS_INDEX).unlink(missing_ok=True)
        return len(files)


class ClipKeeper:
    """Keeps a clip around every loud_noise event (one at a time), from the live audio ring."""

    def __init__(
        self,
        clips: SoundClips,
        audio: Callable[[], Any],
        allowed: Callable[[float], bool],
        log: Callable[[Dict[str, Any]], None],
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime],
        sleep: Callable[[float], Any] = time.sleep,
    ):
        """``allowed(start)`` checks the entire buffered interval for conversation audio."""
        self.clips = clips
        self._audio = audio
        self._allowed = allowed
        self._log = log
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.kept = 0
        self.error: Optional[BaseException] = None

    def observe(self, event: Any) -> None:
        """Called for every sensed event (the pet engine's on_event)."""
        if event.kind != "loud_noise" or self.error is not None or not self._allowed(event.ts - CLIP_PRE_SECONDS):
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return  # this noise is inside the clip being kept
            self._thread = threading.Thread(target=self._keep, args=(event,), name="tapo-clip-keeper", daemon=True)
            self._thread.start()

    def join(self, timeout: Optional[float] = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _keep(self, event: Any) -> None:
        try:
            while (remaining := event.ts + CLIP_POST_SECONDS - self._clock()) > 0:
                self._sleep(min(0.25, remaining))
            if not self._allowed(event.ts - CLIP_PRE_SECONDS):
                return
            audio = self._audio()
            elapsed = self._clock() - event.ts
            pcm = audio.recent(min(audio.buffer_seconds, CLIP_PRE_SECONDS + elapsed))
            if not self._allowed(event.ts - CLIP_PRE_SECONDS):
                return
            tail = int(max(0.0, elapsed - CLIP_POST_SECONDS) * audio.sample_rate) * 2
            if tail:
                pcm = pcm[: max(0, len(pcm) - tail)]
            rms, floor = float(event.data.get("rms", 0.0)), float(event.data.get("floor", 0.0))
            details = {"peak_db": round(db(rms), 1), "above_floor_db": round(db(rms) - db(floor), 1)}
            at = self._wall_clock() - timedelta(seconds=elapsed)
            entry = self.clips.keep(event.kind, pcm, audio.sample_rate, at=at, details=details)
            self.kept += 1
            self._log({"type": "heard_kept", "id": entry["id"], "seconds": entry["seconds"], **details})
        except Exception as exc:  # the pet goes on; no more clips this run
            self.error = exc
            self._log({"type": "heard_error", "error": f"{type(exc).__name__}: {exc}"})
