"""Persistent body runtime: one speaker queue, one video decoder and one audio decoder.

The always-on pet, games and agents react many times per second. Opening a new
RTSP connection per frame or per audio window is far too slow, and go2rtc cuts
the current clip whenever a new one is posted. This module keeps:

  SpeakerQueue  clips played strictly one after another through go2rtc
  FrameStream   one ffmpeg process decoding video to fixed-size raw frames
  AudioStream   one ffmpeg process decoding audio to PCM chunks with RMS levels
  Body          a facade sharing one PTZ session, the speaker queue and the streams
                (muted: no speaker at all, every sound left out)
  DiscreetBody  a body whose own sounds are left out while the speaker stays for others
"""

from __future__ import annotations

import math
import operator
import queue
import subprocess
import sys
import threading
import time
import uuid
import wave
from array import array
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

from . import paths
from .config import Config
from .errors import ConfigError
from .expressions import resolve_emotion
from .files import exclusive_lock
from .gestures import play_gesture, resolve_gesture_steps
from .media import MediaSource, ffmpeg_input_for_source, mic_gain_args, parse_media_source
from .phrases import phrase_audio, require_phrase
from .proc import audio_duration_seconds, missing_executable_error, require_real_executable, uv_sync_hint
from .ptz import clamp_position, validate_position, validate_speed
from .security import mask_secret
from .speaker import send_audio_go2rtc, stop_audio_go2rtc
from .voice import require_spoken_text, speech_audio

DEFAULT_TAIL_SECONDS = 0.35
# Slow enough for the motor to stay quiet, fast enough to look alive (about 4 s across half the range).
LOOK_SPEED = 0.3
# Dry runs only: how far (in -1..1 units) the head travels per second at speed 1.
DRY_RUN_LOOK_UNITS_PER_SECOND = 0.5
DURATION_CACHE_LIMIT = 512
STDERR_TAIL_LINES = 12
FPS_WINDOW_FRAMES = 30
MAX_FPS = 60.0
MAX_FRAME_SIDE = 4096
CLOSE_TIMEOUT_SECONDS = 5.0
NETWORK_SOURCE_KINDS = {"camera", "url"}
FILE_SOURCE_KINDS = {"file", "loop-file"}
BODY_LOCK_FILE = "body.lock"

Clock = Callable[[], float]

_duration_cache: Dict[Tuple[str, int], float] = {}
_duration_lock = threading.Lock()


@contextmanager
def body_lock(camera: str) -> Iterator[Path]:
    """Reserve the camera head and speaker for a long-running controller.

    Each one runs its own choreography: a second one would cut the first one's moves short
    (every gesture step ends with a PTZ stop) and replace its clips on the speaker. The lock
    is per camera (other cameras of the bridge home run at the same time) and held for the
    whole run; the OS drops it when the process dies. Rehearsals (RecordingBody, a local
    speaker), one-shot commands and the MCP tools do not take it.
    """
    path = paths.camera_runtime_file(BODY_LOCK_FILE, camera)

    def busy() -> RuntimeError:
        return RuntimeError(f"Another controller is using the camera (lock: {path}). Stop it first.")

    with exclusive_lock(path, 0.0, busy):
        yield path


def require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(f"Missing numpy. Install the optional extra: {uv_sync_hint('vision')}") from exc
    return np


@contextmanager
def body_lease(config: Config, *, speaker: bool = True) -> Iterator[None]:
    """Reserve both the sensing body and its explicitly routed speaker."""
    from .devices import speaker_config

    profiles = {config.camera_profile}
    if speaker:
        profiles.add(speaker_config(config).camera_profile)
    with ExitStack() as stack:
        for profile in sorted(profiles):
            stack.enter_context(body_lock(profile))
        yield


def _wav_duration(path: Path) -> Optional[float]:
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    except (wave.Error, EOFError):
        # Not plain PCM (float or extensible WAV): ffprobe measures it instead.
        return None


def clip_duration_seconds(path: Path) -> float:
    """Playback length of an audio file, cached per path and modification time."""
    key = (str(path), path.stat().st_mtime_ns)
    with _duration_lock:
        cached = _duration_cache.get(key)
    if cached is not None:
        return cached
    duration = _wav_duration(path) if path.suffix.lower() == ".wav" else None
    if duration is None:
        duration = audio_duration_seconds(str(path))
    with _duration_lock:
        if len(_duration_cache) >= DURATION_CACHE_LIMIT:
            _duration_cache.clear()
        _duration_cache[key] = duration
    return duration


@dataclass
class _Clip:
    path: Path
    duration: float
    done: threading.Event = field(default_factory=threading.Event)


class SpeakerQueue:
    """Plays audio files through go2rtc strictly one after another.

    go2rtc answers when playback starts and a new POST replaces the current clip, so
    the worker waits for each clip's duration plus ``tail_seconds`` before the next.
    A failure in the worker drops the queued clips and is raised to the next caller
    of play(), wait() or close().
    """

    def __init__(
        self,
        config: Config,
        stream_name: Optional[str] = None,
        tail_seconds: float = DEFAULT_TAIL_SECONDS,
        *,
        clock: Clock = time.monotonic,
        sleep: Optional[Callable[[float], Any]] = None,
    ):
        if tail_seconds < 0:
            raise ConfigError(f"Speaker tail must be >= 0 seconds; got {tail_seconds}")
        from .devices import speaker_config

        self.config = speaker_config(config)
        self.stream_name = stream_name
        self.tail_seconds = tail_seconds
        self._clock = clock
        self._wake = threading.Event()
        # The default sleep wakes up early on interrupt() and close().
        self._sleep = sleep or self._wake.wait
        self._cond = threading.Condition()
        # Serializes the play POST with the stop POST, so an interrupt never loses the race.
        self._send_lock = threading.Lock()
        self._queue: Deque[_Clip] = deque()
        self._current: Optional[_Clip] = None
        self._busy_until = 0.0
        self._generation = 0
        self._error: Optional[BaseException] = None
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="tapo-speaker-queue", daemon=True)
        self._worker.start()

    def play(self, path: Any, wait: bool = False) -> Dict[str, Any]:
        """Queue one clip; with wait=True return only after it finished (or was interrupted)."""
        self._raise_pending()
        resolved = paths.resolve_cwd_path(str(path))
        if not resolved.is_file():
            raise RuntimeError(f"Audio file does not exist: {resolved}")
        clip = _Clip(path=resolved, duration=clip_duration_seconds(resolved))
        with self._cond:
            if self._closed:
                raise RuntimeError("Speaker queue is closed")
            starts_in = max(0.0, self._busy_until_locked() - self._clock())
            self._queue.append(clip)
            self._cond.notify_all()
        if wait:
            clip.done.wait()
            self._raise_pending()
        return {"audio": str(resolved), "duration_seconds": round(clip.duration, 3), "starts_in_seconds": round(starts_in, 3)}

    def interrupt(self) -> None:
        """Stop the current clip on the camera speaker and drop every queued clip."""
        with self._cond:
            self._generation += 1
            self._drop_queue_locked()
            self._busy_until = 0.0
            self._wake.set()
            self._cond.notify_all()
        with self._send_lock:
            stop_audio_go2rtc(self.config, self.stream_name)

    def speaking(self) -> bool:
        """True while a clip is queued, playing or inside its tail (mute the microphone then)."""
        with self._cond:
            return self._current is not None or bool(self._queue) or self._clock() < self._busy_until

    def busy_until(self) -> float:
        """Monotonic time at which every queued clip (and its tail) is expected to be done."""
        with self._cond:
            return self._busy_until_locked()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the queue is drained; False on timeout. Raises a pending worker error."""
        with self._cond:
            idle = self._cond.wait_for(lambda: self._closed or (self._current is None and not self._queue), timeout)
        self._raise_pending()
        return idle

    def close(self) -> None:
        """Drop queued clips and stop the worker. Playback already started on go2rtc continues."""
        with self._cond:
            self._closed = True
            self._drop_queue_locked()
            self._wake.set()
            self._cond.notify_all()
        self._worker.join()
        self._raise_pending()

    def __enter__(self) -> "SpeakerQueue":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _busy_until_locked(self) -> float:
        pending = sum(clip.duration + self.tail_seconds for clip in self._queue)
        return max(self._clock(), self._busy_until) + pending

    def _drop_queue_locked(self) -> None:
        for clip in self._queue:
            clip.done.set()
        self._queue.clear()

    def _raise_pending(self) -> None:
        with self._cond:
            error, self._error = self._error, None
        if error is not None:
            raise error

    def _run(self) -> None:
        clip: Optional[_Clip] = None
        while True:
            with self._cond:
                if clip is not None:
                    # Finishing one clip and picking the next happen under one lock hold,
                    # so speaking() never reports a gap between two queued clips.
                    clip.done.set()
                    self._current = None
                    self._cond.notify_all()
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                clip = self._queue.popleft()
                self._current = clip
                generation = self._generation
                self._busy_until = self._clock() + clip.duration + self.tail_seconds
                self._wake.clear()
            try:
                self._play_clip(clip, generation)
            except Exception as exc:
                with self._cond:
                    self._error = exc
                    self._busy_until = 0.0
                    self._drop_queue_locked()

    def _cancelled(self, generation: int) -> bool:
        with self._cond:
            return self._closed or generation != self._generation

    def _play_clip(self, clip: _Clip, generation: int) -> None:
        with self._send_lock:
            if self._cancelled(generation):
                return
            send_audio_go2rtc(self.config, str(clip.path), self.stream_name)
            with self._cond:
                if self._closed or generation != self._generation:
                    return
                # go2rtc returned when playback started: the clip ends a duration from now.
                deadline = self._clock() + clip.duration + self.tail_seconds
                self._busy_until = deadline
        while not self._cancelled(generation):
            remaining = deadline - self._clock()
            if remaining <= 0:
                return
            self._sleep(remaining)


def describe_source(config: Config, source: MediaSource, stream: Optional[str]) -> str:
    if source.kind == "camera":
        return config.masked_rtsp_url(stream)
    return f"{source.kind}:{mask_secret(source.value)}"


def ffmpeg_stream_command(
    config: Config, source: MediaSource, stream: Optional[str], input_args: Sequence[str] = ()
) -> List[str]:
    """ffmpeg input part for a long-lived decoder: low latency for network sources,
    native speed for files so they behave like a live camera; ``input_args`` go before the input."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if source.kind in NETWORK_SOURCE_KINDS:
        cmd.extend(["-fflags", "nobuffer", "-flags", "low_delay"])
    if source.kind in FILE_SOURCE_KINDS:
        cmd.append("-re")
    return cmd + list(input_args) + ffmpeg_input_for_source(config, source, stream)


class _FfmpegStream:
    """One long-lived ffmpeg process whose stdout a reader thread consumes.

    If ffmpeg exits for any reason other than reaching the end of a non-looping file,
    every accessor raises RuntimeError with the masked stderr tail; nothing restarts it.
    """

    media = ""

    def _start(
        self,
        config: Config,
        source: MediaSource,
        stream: Optional[str],
        output_args: List[str],
        clock: Clock,
        input_args: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.source = source
        self.description = describe_source(config, source, stream)
        self._clock = clock
        self._cond = threading.Condition()
        self._closed = False
        self._returncode: Optional[int] = None
        self._reader_error: Optional[BaseException] = None
        self._stderr_lines: Deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        cmd = ffmpeg_stream_command(config, source, stream, input_args) + output_args
        require_real_executable("ffmpeg")  # close() must be able to stop it
        try:
            self._process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError as exc:
            raise missing_executable_error("ffmpeg") from exc
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name=f"tapo-{self.media}-stderr", daemon=True)
        self._reader_thread = threading.Thread(target=self._read_loop, name=f"tapo-{self.media}-reader", daemon=True)
        self._stderr_thread.start()
        self._reader_thread.start()

    @property
    def ended(self) -> bool:
        """True once a non-looping file source was decoded to the end."""
        with self._cond:
            return self._ended_locked()

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        if self._process.poll() is None:
            self._process.terminate()
        try:
            self._process.wait(timeout=CLOSE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader_thread.join(timeout=CLOSE_TIMEOUT_SECONDS)
        self._stderr_thread.join(timeout=CLOSE_TIMEOUT_SECONDS)
        for pipe in (self._process.stdout, self._process.stderr):
            if pipe is not None:
                pipe.close()

    def __enter__(self) -> "_FfmpegStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _consume(self, stdout: Any) -> None:
        raise NotImplementedError

    def _on_stopped(self) -> None:
        """Hook run by the reader thread once ffmpeg's output is finished."""

    def _read_loop(self) -> None:
        try:
            self._consume(self._process.stdout)
        except Exception as exc:
            with self._cond:
                self._reader_error = exc
            self._process.kill()
        returncode = self._process.wait()
        self._stderr_thread.join(timeout=CLOSE_TIMEOUT_SECONDS)
        with self._cond:
            self._returncode = returncode
            self._cond.notify_all()
        self._on_stopped()

    def _drain_stderr(self) -> None:
        for raw in iter(self._process.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._stderr_lines.append(line)

    def _stopped_locked(self) -> bool:
        return self._closed or self._returncode is not None or self._reader_error is not None

    def _ended_locked(self) -> bool:
        return self.source.kind == "file" and self._returncode == 0 and self._reader_error is None

    def _failure_locked(self) -> Optional[str]:
        if self._closed:
            return f"{self.media.capitalize()} stream from {self.description} is closed"
        if self._reader_error is not None:
            return mask_secret(f"Reading the {self.media} stream from {self.description} failed: {self._reader_error}")
        if self._returncode is not None and not self._ended_locked():
            tail = " | ".join(self._stderr_lines)
            detail = f": {tail}" if tail else ""
            return mask_secret(f"ffmpeg {self.media} stream from {self.description} exited with code {self._returncode}{detail}")
        return None

    def _raise_if_failed_locked(self) -> None:
        failure = self._failure_locked()
        if failure is not None:
            raise RuntimeError(failure)


class FrameStream(_FfmpegStream):
    """Latest decoded frame of a video source, scaled and padded to exactly width x height.

    Frames are read-only numpy arrays (HxWx3 BGR, or HxW when gray); copy one before
    drawing on it.
    """

    media = "video"

    def __init__(
        self,
        config: Config,
        source: Optional[str] = None,
        fps: float = 5.0,
        width: int = 320,
        height: int = 180,
        gray: bool = False,
        *,
        clock: Clock = time.monotonic,
        camera_stream: Optional[str] = None,
        keyframes: bool = False,
        keep: int = 1,
    ):
        """``camera_stream`` reads another stream of the camera than the sensor stream (the main
        stream1 for full-resolution stills); other sources ignore it. ``keyframes`` decodes only the
        stream's keyframes, each as it comes (``fps`` is then not used): a Tapo sends one every 2 s, sharp
        pictures for very little work, which is what recognizing people needs. The last ``keep`` frames stay
        readable with recent()."""
        if not 0.0 < fps <= MAX_FPS:
            raise ConfigError(f"Frame rate must be in (0, {MAX_FPS:g}]; got {fps}")
        if not (0 < width <= MAX_FRAME_SIDE and 0 < height <= MAX_FRAME_SIDE):
            raise ConfigError(f"Frame size must be within 1..{MAX_FRAME_SIDE} pixels per side; got {width}x{height}")
        if keep < 1:
            raise ConfigError(f"A frame stream keeps at least one frame; got {keep}")
        self._np = require_numpy()
        self.fps = fps
        self.width = width
        self.height = height
        self.gray = gray
        self.shape: Tuple[int, ...] = (height, width) if gray else (height, width, 3)
        self._frame_bytes = width * height * (1 if gray else 3)
        self._frame: Any = None
        self._timestamp = 0.0
        self._counter = 0
        self._arrivals: Deque[float] = deque(maxlen=FPS_WINDOW_FRAMES)
        self._recent: Deque[Tuple[float, Any]] = deque(maxlen=keep)
        parsed = parse_media_source(source or config.video_source, "video")
        stream = (camera_stream or config.sensor_stream) if parsed.kind == "camera" else None
        video_filter = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        timing = ["-fps_mode", "passthrough"] if keyframes else []
        output_args = [
            "-an",
            "-sn",
            "-vf",
            video_filter if keyframes else f"{video_filter},fps={fps:g}",
            *timing,
            "-pix_fmt",
            "gray" if gray else "bgr24",
            "-f",
            "rawvideo",
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        self._start(config, parsed, stream, output_args, clock, ["-skip_frame", "nokey"] if keyframes else [])

    def latest(self, timeout: float = 2.0) -> Tuple[float, Any]:
        """(monotonic timestamp, frame) of the newest frame, waiting for the first one."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None or self._stopped_locked(), timeout)
            self._raise_if_failed_locked()
            if self._frame is None:
                if self._ended_locked():
                    raise RuntimeError(f"Video source ended without producing a frame: {self.description}")
                raise TimeoutError(f"No video frame within {timeout}s from {self.description}")
            return self._timestamp, self._frame

    def recent(self, seconds: float) -> List[Tuple[float, Any]]:
        """The kept frames (``keep``) that arrived in the last ``seconds``, oldest first: none yet is no error."""
        with self._cond:
            self._raise_if_failed_locked()
            now = self._clock()
            return [(ts, frame) for ts, frame in self._recent if now - ts <= seconds]

    def wait_for_new(self, after_counter: int, timeout: float = 2.0) -> Tuple[int, float, Any]:
        """(counter, timestamp, frame) of the first frame newer than ``after_counter``.

        Raises EOFError once a non-looping file has no newer frame left."""
        with self._cond:
            self._cond.wait_for(lambda: self._counter > after_counter or self._stopped_locked(), timeout)
            self._raise_if_failed_locked()
            if self._counter > after_counter:
                return self._counter, self._timestamp, self._frame
            if self._ended_locked():
                raise EOFError(f"Video source ended: {self.description}")
            raise TimeoutError(f"No new video frame within {timeout}s from {self.description}")

    def stats(self) -> Dict[str, Any]:
        with self._cond:
            arrivals = list(self._arrivals)
            span = arrivals[-1] - arrivals[0] if len(arrivals) >= 2 else 0.0
            return {
                "source": self.description,
                "width": self.width,
                "height": self.height,
                "gray": self.gray,
                "target_fps": self.fps,
                "fps": round((len(arrivals) - 1) / span, 2) if span > 0 else 0.0,
                "frames": self._counter,
                "age_seconds": round(self._clock() - self._timestamp, 3) if self._frame is not None else None,
                "running": not self._stopped_locked(),
                "ended": self._ended_locked(),
                "error": self._failure_locked(),
            }

    def _consume(self, stdout: Any) -> None:
        np = self._np
        while True:
            # Popen's buffered pipe returns a full frame or a short read at EOF.
            data = stdout.read(self._frame_bytes)
            if len(data) < self._frame_bytes:
                return
            frame = np.frombuffer(data, dtype=np.uint8).reshape(self.shape)
            now = self._clock()
            with self._cond:
                self._frame = frame
                self._timestamp = now
                self._counter += 1
                self._arrivals.append(now)
                self._recent.append((now, frame))
                self._cond.notify_all()


def pcm16_rms(chunk: bytes) -> float:
    """RMS level of signed 16-bit little-endian mono PCM, normalized to 0..1."""
    samples = array("h")
    samples.frombytes(chunk[: len(chunk) - len(chunk) % 2])
    if not samples:
        return 0.0
    if sys.byteorder == "big":
        samples.byteswap()
    return math.sqrt(sum(map(operator.mul, samples, samples)) / len(samples)) / 32768.0


AudioChunk = Tuple[float, bytes, float]


class AudioStream(_FfmpegStream):
    """Live mono PCM (s16le) of an audio source: level, recent audio and chunk subscribers.

    Subscribers get (monotonic timestamp, chunk bytes, rms) tuples; a final None marks
    the end of the stream (check ``ended`` or call level() to raise the reason).
    """

    media = "audio"

    def __init__(
        self,
        config: Config,
        source: Optional[str] = None,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        buffer_seconds: float = 10.0,
        *,
        clock: Clock = time.monotonic,
        processor: Optional[Any] = None,
    ):
        if not 8000 <= sample_rate <= 48000:
            raise ConfigError(f"Sample rate must be within 8000..48000 Hz; got {sample_rate}")
        if not 10 <= chunk_ms <= 1000:
            raise ConfigError(f"Chunk length must be within 10..1000 ms; got {chunk_ms}")
        if not 0.0 < buffer_seconds <= 600.0:
            raise ConfigError(f"Audio buffer must be in (0, 600] seconds; got {buffer_seconds}")
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        if processor is not None:
            expected = getattr(processor, "capture_rate", 16000)
            if sample_rate not in (8000, 16000, 24000) or chunk_ms != 20 or sample_rate != expected:
                raise ConfigError(
                    f"Microphone cleanup requires {expected} Hz audio in 20 ms chunks; got {sample_rate} Hz / {chunk_ms} ms"
                )
        self.processor = processor
        self._subscriber_drops = 0
        self.buffer_seconds = buffer_seconds
        self._chunk_bytes = int(sample_rate * chunk_ms / 1000) * 2
        self._ring: Deque[bytes] = deque(maxlen=math.ceil(buffer_seconds * 1000 / chunk_ms))
        self._level = 0.0
        self._chunks = 0
        self._timestamp = 0.0
        self._subscribers: List["queue.Queue[Optional[AudioChunk]]"] = []
        parsed = parse_media_source(source or config.audio_source, "audio")
        stream = config.rtsp_stream if parsed.kind == "camera" else None
        output_args = [
            "-vn",
            "-sn",
            *mic_gain_args(config),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-acodec",
            "pcm_s16le",
            "-f",
            "s16le",
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        self._start(config, parsed, stream, output_args, clock)

    def level(self) -> float:
        """RMS (0..1) of the newest chunk."""
        with self._cond:
            self._raise_if_failed_locked()
            return self._level

    def recent(self, seconds: float) -> bytes:
        """The last ``seconds`` of PCM (less while the buffer is still filling)."""
        if not 0.0 < seconds <= self.buffer_seconds:
            raise ConfigError(f"recent() seconds must be in (0, {self.buffer_seconds:g}]; got {seconds}")
        wanted = int(seconds * self.sample_rate) * 2
        with self._cond:
            self._raise_if_failed_locked()
            data = b"".join(self._ring)
        return data[-wanted:]

    def subscribe(self, maxsize: int = 200) -> "queue.Queue[Optional[AudioChunk]]":
        """A queue fed with every new chunk; the oldest entry is dropped when it is full."""
        if maxsize < 1:
            raise ConfigError(f"Subscriber queue size must be >= 1; got {maxsize}")
        subscriber: "queue.Queue[Optional[AudioChunk]]" = queue.Queue(maxsize=maxsize)
        with self._cond:
            self._raise_if_failed_locked()
            if self._stopped_locked():
                _offer(subscriber, None)
            else:
                self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: "queue.Queue[Optional[AudioChunk]]") -> None:
        with self._cond:
            if subscriber not in self._subscribers:
                raise RuntimeError("This queue is not subscribed to the audio stream")
            self._subscribers.remove(subscriber)

    def stats(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "source": self.description,
                "sample_rate": self.sample_rate,
                "chunk_ms": self.chunk_ms,
                "chunks": self._chunks,
                "level": round(self._level, 4),
                "age_seconds": round(self._clock() - self._timestamp, 3) if self._chunks else None,
                "subscribers": len(self._subscribers),
                "subscriber_drops": self._subscriber_drops,
                "running": not self._stopped_locked(),
                "ended": self._ended_locked(),
                "error": self._failure_locked(),
            }

    def _consume(self, stdout: Any) -> None:
        while True:
            data = stdout.read(self._chunk_bytes)
            if len(data) < self._chunk_bytes:
                return  # the source ended: part of a chunk is no chunk for the processing or the speech activity
            now = self._clock()
            if self.processor is not None:
                data = self.processor.capture(data, now)
            rms = pcm16_rms(data)
            with self._cond:
                self._ring.append(data)
                self._level = rms
                self._chunks += 1
                self._timestamp = now
                subscribers = list(self._subscribers)
                self._cond.notify_all()
            for subscriber in subscribers:
                self._subscriber_drops += _offer(subscriber, (now, data, rms))

    def _on_stopped(self) -> None:
        with self._cond:
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            _offer(subscriber, None)


def _offer(subscriber: "queue.Queue[Any]", item: Any) -> int:
    """Put without blocking the reader: a slow subscriber loses its oldest entries."""
    dropped = 0
    while True:
        try:
            subscriber.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                subscriber.get_nowait()
                dropped += 1
            except queue.Empty:
                pass


class MutedSpeaker:
    """The speaker of a muted body: it never plays and never reaches the camera speaker."""

    def play(self, path: Any, wait: bool = False) -> Dict[str, Any]:
        raise RuntimeError("A muted body plays no sound")

    def speaking(self) -> bool:
        return False

    def wait(self, timeout: Optional[float] = None) -> bool:
        return True

    def interrupt(self) -> None:
        pass

    def close(self) -> None:
        pass


class Body:
    """One PTZ session, one speaker queue and lazily opened sensor streams, shared by
    every behavior of a long-running pet, game or agent.

    Movements are serialized (a second gesture waits for the first), and moving()
    lets sensors ignore the camera's own motion. ``speaker`` replaces the clip queue
    with another object of the same interface (play, speaking, wait, interrupt, close),
    such as the live voice of 'opticnerve live'. A ``muted`` body ('live --mute') has
    no speaker: say, sound and phrase only check their names and play nothing, and an
    emotion is only its gesture; nothing is rendered either (a line may cost a TTS call).
    """

    def __init__(
        self,
        config: Config,
        speaker_stream: Optional[str] = None,
        *,
        video_source: Optional[str] = None,
        audio_source: Optional[str] = None,
        fps: float = 5.0,
        width: int = 320,
        height: int = 180,
        gray: bool = False,
        tail_seconds: float = DEFAULT_TAIL_SECONDS,
        audio_rate: int = 16000,
        audio_chunk_ms: int = 30,
        speaker: Optional[Any] = None,
        muted: bool = False,
        audio_processor: Optional[Any] = None,
    ):
        if muted and (speaker is not None or speaker_stream is not None):
            raise ConfigError("A muted body has no speaker: drop the speaker and the speaker stream")
        self.config = config
        self.muted = muted
        from .ptz import create_ptz

        self.ptz = create_ptz(config)
        if muted:
            self.speaker: Any = MutedSpeaker()
        else:
            self.speaker = speaker if speaker is not None else SpeakerQueue(config, speaker_stream, tail_seconds)
        self._video_source = video_source
        self._audio_source = audio_source
        self._audio_options: Dict[str, Any] = {"sample_rate": audio_rate, "chunk_ms": audio_chunk_ms}
        if audio_processor is not None:
            self._audio_options["processor"] = audio_processor
        # A second of frames stays readable (recent()): recognizing people on a source without keyframes (a file,
        # a webcam) votes over several of them.
        self._frame_options: Dict[str, Any] = {"fps": fps, "width": width, "height": height, "gray": gray, "keep": math.ceil(fps)}
        if config.is_usb_camera:
            # One sharp USB feed serves recognition, watching, conversations, and detail inspection.
            self._frame_options.update(width=1920, height=1080)
        self._frames: Optional[FrameStream] = None
        self._audio: Optional[AudioStream] = None
        self._streams_lock = threading.Lock()
        self._motion_lock = threading.Lock()
        self._moving = threading.Event()
        self._motion_ended_at: Optional[float] = None
        self._still_lock = threading.Lock()
        self._still: Optional[Tuple[Optional[float], Tuple[float, float]]] = None
        self._closed = False

    @property
    def video_source(self) -> Optional[str]:
        """The video source the body reads (None: the camera)."""
        return self._video_source

    def frames(self) -> FrameStream:
        with self._streams_lock:
            self._require_open()
            if self._frames is None:
                self._frames = FrameStream(self.config, self._video_source, **self._frame_options)
            return self._frames

    def audio(self) -> AudioStream:
        with self._streams_lock:
            self._require_open()
            if self._audio is None:
                self._audio = AudioStream(self.config, self._audio_source, **self._audio_options)
            return self._audio

    def say(self, text: str, voice: Optional[str] = None, wait: bool = False) -> Dict[str, Any]:
        if self.muted:
            require_spoken_text(text)
            return {"speech": self.config.speech, "muted": True}
        audio = speech_audio(self.config, text, voice)
        return {"speech": self.config.speech, **self.speaker.play(audio, wait)}

    def sound(self, name: str, wait: bool = False) -> Dict[str, Any]:
        from .sounds import require_sound, sound_path

        if self.muted:
            require_sound(name)
            return {"sound": name, "muted": True}
        return {"sound": name, **self.speaker.play(sound_path(self.config, name), wait)}

    def phrase(self, name: str, wait: bool = False) -> Dict[str, Any]:
        if self.muted:
            require_phrase(self.config, name)
            return {"phrase": name, "speech": self.config.speech, "muted": True}
        return {"phrase": name, "speech": self.config.speech, **self.speaker.play(phrase_audio(self.config, name), wait)}

    def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
        with self._motion():
            return play_gesture(self.config, name, False, speed_scale, session=self.ptz)

    def move(self, direction: str, seconds: float, speed: float) -> Dict[str, Any]:
        with self._motion():
            self.ptz.move(direction, seconds, speed)
        return {"moved": direction, "seconds": seconds, "speed": speed}

    def position(self) -> Tuple[float, float]:
        return self.ptz.position()

    def still_position(self) -> Optional[Tuple[float, float]]:
        """Where the head points while it stands still, asked once per stillness; None while it moves."""
        if self._moving.is_set():
            return None
        with self._still_lock:
            since = self._motion_ended_at
            if self._still is not None and self._still[0] == since:
                return self._still[1]
            position = self.ptz.position()
            if self._moving.is_set() or self._motion_ended_at != since:
                return None
            self._still = (since, position)
            return position

    def look_at(self, pan: float, tilt: float, speed: float = LOOK_SPEED) -> Dict[str, Any]:
        """Turn the head to an absolute position (-1..1 on both axes) and report where it settled."""
        with self._motion():
            settled = self.ptz.look_at(pan, tilt, speed)
        return {"look_at": [pan, tilt], "position": [round(settled[0], 3), round(settled[1], 3)], "speed": speed}

    def inspect_detail(self, factor: float = 2.0) -> bytes:
        """Temporarily zoom the centered view, with motion/sensing held until the wide view is restored."""
        from .devices import capabilities
        from .pet.pictures import frame_shift, jpeg

        if not capabilities(self.config).digital_zoom:
            raise ConfigError("This body does not support digital zoom")
        if not 1 <= factor <= 4:
            raise ConfigError("Digital zoom must be from 1 to 4")
        frames = self.frames()
        frames.latest(timeout=15)
        with self._motion():
            previous = self.ptz.zoom()
            try:
                self.ptz.zoom(factor)
                ready = time.monotonic() + 0.5
                deadline = ready + 10
                counter, last, still = 0, None, 0
                while time.monotonic() < deadline:
                    counter, timestamp, frame = frames.wait_for_new(counter, timeout=2)
                    if timestamp < ready:
                        continue
                    still = still + 1 if last is not None and frame_shift(last, frame) < 0.75 else 0
                    if still >= 2:
                        return jpeg(frame)
                    last = frame
                raise TimeoutError("Pocket detail view did not settle within 10 seconds")
            finally:
                self.ptz.zoom(previous)
                # Do not let the watcher use the remaining zoomed frames in its wide-angle map.
                restored = time.monotonic() + 0.5
                counter = 0
                while True:
                    counter, timestamp, _ = frames.wait_for_new(counter, timeout=2)
                    if timestamp >= restored:
                        break

    def express(self, emotion: str) -> Dict[str, Any]:
        """Queue the emotion's sound, then play its gesture, so sound and movement overlap."""
        from .sounds import require_sound, sound_path

        spec = resolve_emotion(self.config, emotion)
        # Validate the gesture before any sound starts.
        resolve_gesture_steps(spec.gesture, 1.0)
        if self.muted:
            require_sound(spec.sound)
            sound_result: Dict[str, Any] = {"muted": True}
        else:
            sound_result = self.speaker.play(sound_path(self.config, spec.sound))
        return {
            "emotion": spec.name,
            "gesture": spec.gesture,
            "sound": spec.sound,
            "sound_result": sound_result,
            "gesture_result": self.gesture(spec.gesture),
        }

    def moving(self) -> bool:
        return self._moving.is_set()

    def speaking(self) -> bool:
        return self.speaker.speaking()

    def seconds_since_motion(self) -> float:
        """0 while moving, infinity if the head never moved; sensors can wait for the image to settle."""
        if self._moving.is_set():
            return 0.0
        ended_at = self._motion_ended_at
        return math.inf if ended_at is None else max(0.0, time.monotonic() - ended_at)

    def close(self) -> None:
        """Close the sensor streams and the speaker queue (every PTZ move already ends with Stop)."""
        with self._streams_lock:
            self._closed = True
            streams: List[_FfmpegStream] = [stream for stream in (self._frames, self._audio) if stream is not None]
            self._frames = None
            self._audio = None
        try:
            for stream in streams:
                stream.close()
        finally:
            try:
                self.speaker.close()
            finally:
                self.ptz.close()

    def __enter__(self) -> "Body":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Body is closed")

    @contextmanager
    def _motion(self) -> Iterator[None]:
        with self._motion_lock:
            self._moving.set()
            try:
                yield
            finally:
                self._motion_ended_at = time.monotonic()
                self._moving.clear()


class DiscreetBody:
    """The body as the pet engine and the inner mind see it in 'live --discreet': their own sounds are left out
    (say, sound and phrase only check their names, an emotion is only its gesture) and everything else is the
    wrapped body, so the head, the streams and the speaker the conversations talk through stay one."""

    muted = True

    def __init__(self, body: Any):
        self._body = body

    def __getattr__(self, name: str) -> Any:
        return getattr(self._body, name)

    def say(self, text: str, voice: Optional[str] = None, wait: bool = False) -> Dict[str, Any]:
        require_spoken_text(text)
        return {"speech": self._body.config.speech, "muted": True}

    def sound(self, name: str, wait: bool = False) -> Dict[str, Any]:
        from .sounds import require_sound

        require_sound(name)
        return {"sound": name, "muted": True}

    def phrase(self, name: str, wait: bool = False) -> Dict[str, Any]:
        require_phrase(self._body.config, name)
        return {"phrase": name, "speech": self._body.config.speech, "muted": True}

    def express(self, emotion: str) -> Dict[str, Any]:
        from .sounds import require_sound

        spec = resolve_emotion(self._body.config, emotion)
        resolve_gesture_steps(spec.gesture, 1.0)
        require_sound(spec.sound)
        return {
            "emotion": spec.name,
            "gesture": spec.gesture,
            "sound": spec.sound,
            "sound_result": {"muted": True},
            "gesture_result": self._body.gesture(spec.gesture),
        }


class _RecordingPresets:
    """Camera presets at the simulated head's positions, for the life of its body."""

    def __init__(self, body: RecordingBody):
        self.body = body
        self.saved: Dict[str, Tuple[str, Tuple[float, float]]] = {}

    def presets(self) -> List[Dict[str, str]]:
        return [{"token": token, "name": name} for token, (name, _) in self.saved.items()]

    def save_preset(self, name: str) -> str:
        token = uuid.uuid4().hex
        self.saved[token] = (name, self.body.position())
        return token

    def remove_preset(self, token: str) -> None:
        del self.saved[token]

    def goto_preset(self, token: str) -> str:
        _, position = self.saved[token]
        self.body.look_at(*position)
        return token


class RecordingBody:
    """Drop-in stand-in for Body that never touches the camera head or speaker.

    Every action is validated like the real one (unknown gestures, emotions, sounds or
    phrases still fail) and appended to ``actions``; sensors still open real streams
    from the configured sources, so behaviors and games can be developed against a
    recorded clip (--video-source loop-file:...) without a camera. Movements take
    their real duration (scaled by ``time_scale``) so timing logic behaves as live.
    ``muted`` stands for a muted Body: sounds are recorded without being rendered and take no time.
    """

    def __init__(
        self,
        config: Config,
        *,
        video_source: Optional[str] = None,
        audio_source: Optional[str] = None,
        fps: float = 5.0,
        width: int = 320,
        height: int = 180,
        gray: bool = False,
        time_scale: float = 1.0,
        on_action: Optional[Callable[[Dict[str, Any]], None]] = None,
        audio_rate: int = 16000,
        audio_chunk_ms: int = 30,
        position: Tuple[float, float] = (0.0, 0.0),
        muted: bool = False,
        audio_processor: Optional[Any] = None,
    ):
        if time_scale < 0:
            raise ConfigError(f"time_scale must be >= 0; got {time_scale}")
        self.config = config
        self.muted = muted
        self.actions: List[Dict[str, Any]] = []
        self._time_scale = time_scale
        self._on_action = on_action
        self._video_source = video_source
        self._audio_source = audio_source
        self._audio_options: Dict[str, Any] = {"sample_rate": audio_rate, "chunk_ms": audio_chunk_ms}
        if audio_processor is not None:
            self._audio_options["processor"] = audio_processor
        # A second of frames stays readable (recent()): recognizing people on a source without keyframes (a file,
        # a webcam) votes over several of them.
        self._frame_options: Dict[str, Any] = {"fps": fps, "width": width, "height": height, "gray": gray, "keep": math.ceil(fps)}
        self._frames: Optional[FrameStream] = None
        self._audio: Optional[AudioStream] = None
        self._lock = threading.Lock()
        self._moving = threading.Event()
        self._motion_ended_at: Optional[float] = None
        self._speaking_until = 0.0
        validate_position(*position)
        self._position = (float(position[0]), float(position[1]))
        self.ptz = _RecordingPresets(self)

    def _record(self, action: Dict[str, Any]) -> Dict[str, Any]:
        entry = {"dry_run": True, **action}
        with self._lock:
            self.actions.append(entry)
        if self._on_action is not None:
            self._on_action(entry)
        return entry

    def _speak_for(self, path: Path) -> float:
        duration = clip_duration_seconds(path)
        self._speaking_until = max(self._speaking_until, time.monotonic()) + duration * self._time_scale
        return duration

    def _hold(self, seconds: float) -> None:
        self._moving.set()
        try:
            time.sleep(seconds * self._time_scale)
        finally:
            self._motion_ended_at = time.monotonic()
            self._moving.clear()

    @property
    def video_source(self) -> Optional[str]:
        """The video source the body reads (None: the camera)."""
        return self._video_source

    def frames(self) -> FrameStream:
        with self._lock:
            if self._frames is None:
                self._frames = FrameStream(self.config, self._video_source, **self._frame_options)
            return self._frames

    def audio(self) -> AudioStream:
        with self._lock:
            if self._audio is None:
                self._audio = AudioStream(self.config, self._audio_source, **self._audio_options)
            return self._audio

    def say(self, text: str, voice: Optional[str] = None, wait: bool = False) -> Dict[str, Any]:
        if self.muted:
            require_spoken_text(text)
            return self._record({"action": "say", "text": text, "muted": True})
        audio = speech_audio(self.config, text, voice)
        return self._record({"action": "say", "text": text, "duration": self._speak_for(audio)})

    def sound(self, name: str, wait: bool = False) -> Dict[str, Any]:
        from .sounds import require_sound, sound_path

        if self.muted:
            require_sound(name)
            return self._record({"action": "sound", "sound": name, "muted": True})
        return self._record({"action": "sound", "sound": name, "duration": self._speak_for(sound_path(self.config, name))})

    def phrase(self, name: str, wait: bool = False) -> Dict[str, Any]:
        if self.muted:
            require_phrase(self.config, name)
            return self._record({"action": "phrase", "phrase": name, "muted": True})
        audio = phrase_audio(self.config, name)
        return self._record({"action": "phrase", "phrase": name, "duration": self._speak_for(audio)})

    def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
        steps = resolve_gesture_steps(name, speed_scale)
        duration = sum(step["seconds"] + step["pause"] for step in steps)
        entry = self._record({"action": "gesture", "gesture": name, "duration": duration})
        self._hold(duration)
        return entry

    def move(self, direction: str, seconds: float, speed: float) -> Dict[str, Any]:
        from .ptz import direction_vector, validate_move_seconds

        direction_vector(direction, speed)
        validate_move_seconds(seconds)
        entry = self._record({"action": "move", "direction": direction, "seconds": seconds, "speed": speed})
        self._hold(seconds)
        return entry

    def position(self) -> Tuple[float, float]:
        return self._position

    def still_position(self) -> Optional[Tuple[float, float]]:
        return None if self._moving.is_set() else self._position

    def look_at(self, pan: float, tilt: float, speed: float = LOOK_SPEED) -> Dict[str, Any]:
        validate_position(pan, tilt)
        validate_speed(speed)
        target = (clamp_position(pan), clamp_position(tilt))
        distance = max(abs(target[0] - self._position[0]), abs(target[1] - self._position[1]))
        duration = distance / (speed * DRY_RUN_LOOK_UNITS_PER_SECOND)
        entry = self._record(
            {
                "action": "look_at",
                "pan": target[0],
                "tilt": target[1],
                "position": list(target),
                "speed": speed,
                "duration": duration,
            }
        )
        self._hold(duration)
        self._position = target
        return entry

    def inspect_detail(self, factor: float = 2.0) -> bytes:
        """Rehearse detail inspection with a local crop; never issue a USB zoom command."""
        from .devices import capabilities
        from .pet.pictures import fresh_frame, jpeg

        if not capabilities(self.config).digital_zoom or not 1 <= factor <= 4:
            raise ConfigError("This inspection needs a zoom-capable body and a factor from 1 to 4")
        self._record({"action": "inspect_detail", "factor": factor})
        frame = fresh_frame(self)[1]
        height, width = frame.shape[:2]
        crop_width, crop_height = max(1, round(width / factor)), max(1, round(height / factor))
        x, y = (width - crop_width) // 2, (height - crop_height) // 2
        return jpeg(frame[y : y + crop_height, x : x + crop_width])

    def express(self, emotion: str) -> Dict[str, Any]:
        from .sounds import require_sound, sound_path

        spec = resolve_emotion(self.config, emotion)
        steps = resolve_gesture_steps(spec.gesture, 1.0)
        if self.muted:
            require_sound(spec.sound)
        else:
            self._speak_for(sound_path(self.config, spec.sound))
        duration = sum(step["seconds"] + step["pause"] for step in steps)
        entry = self._record(
            {"action": "express", "emotion": spec.name, "gesture": spec.gesture, "sound": spec.sound, "duration": duration}
        )
        self._hold(duration)
        return entry

    def moving(self) -> bool:
        return self._moving.is_set()

    def speaking(self) -> bool:
        return time.monotonic() < self._speaking_until

    def seconds_since_motion(self) -> float:
        if self._moving.is_set():
            return 0.0
        ended_at = self._motion_ended_at
        return math.inf if ended_at is None else max(0.0, time.monotonic() - ended_at)

    def close(self) -> None:
        with self._lock:
            streams = [stream for stream in (self._frames, self._audio) if stream is not None]
            self._frames = None
            self._audio = None
        for stream in streams:
            stream.close()

    def __enter__(self) -> "RecordingBody":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
