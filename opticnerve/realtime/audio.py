"""Continuous audio output for realtime conversations: the camera speaker as one live stream.

go2rtc stops whatever plays on the camera on every POST /api/streams?dst=..., so the
clip-by-clip SpeakerQueue cannot carry a model voice that arrives as many small chunks.
VoiceBus keeps instead:

  one ffmpeg   reading s16le PCM from stdin and publishing G.711 at 8 kHz over RTSP to the
               local go2rtc as stream <go2rtc_stream>_voice; A-law or mu-law after
               OPTICNERVE_GO2RTC_AUDIO_CODEC (pcma or pcmu), like clip playback
  one POST     /api/streams?dst=<go2rtc_stream>&src=rtsp://127.0.0.1:8554/<stream>_voice,
               without #input=file because the source is already live; start_playback()
               sends it when the conversation starts, not when the publisher starts
  one pacer    a thread writing exactly real-time audio (model audio when some is queued,
               silence otherwise), so the RTSP stream never stalls and clear() drops every
               unplayed sample at once for barge-in

go2rtc accepts a pushed (RTSP ANNOUNCE) stream only into a stream that exists in its
config, so go2rtc.yaml must declare ``<go2rtc_stream>_voice:`` with an empty source
(speaker.write_go2rtc_config does that for each camera's go2rtc stream).
While a conversation runs, nothing else may POST to the camera speaker (SpeakerQueue,
play_sound, say): go2rtc would stop the live voice for it. Sound effects go through mix().
The playback pulls the voice stream as an RTSP client, so it shows as a consumer of
<stream>_voice; check_playback() fails fast once that consumer is gone.

LocalSpeaker offers the same interface over one persistent ffplay, to try conversations
on a laptop without a camera. Raw s16le input is mono by default in ffmpeg and ffplay
(ffplay rejects -ac; -ch_layout only exists since ffmpeg 5.1), so no channel flag is passed.

Sources (checked 2026-10-25):
  https://github.com/AlexxIT/go2rtc/blob/v1.9.15/internal/streams/README.md (stream to camera, live sources)
  https://github.com/AlexxIT/go2rtc/blob/v1.9.15/README.md (incoming streams need an existing stream)
  https://github.com/AlexxIT/go2rtc/blob/v1.9.15/internal/rtsp/README.md (RTSP ingest)
  https://github.com/AlexxIT/go2rtc/blob/v1.9.15/internal/streams/play.go (a new Play stops the previous one)
  https://github.com/AlexxIT/go2rtc/blob/v1.9.15/internal/rtsp/rtsp.go (an RTSP reader is a consumer until it disconnects)
  https://ffmpeg.org/ffplay.html
  ITU-T G.711 A-law, segment tables as in the classic Sun Microsystems g711.c reference
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import time
from array import array
from collections import deque
from functools import lru_cache
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import requests

from ..body import pcm16_rms
from ..config import Config, is_loopback_url
from ..errors import ConfigError
from ..launcher import cli_name
from ..proc import missing_executable_error, require_real_executable
from ..security import mask_secret
from ..speaker import (
    GO2RTC_RTSP_PORT,
    go2rtc_auth,
    go2rtc_failure,
    go2rtc_unreachable,
    stop_audio_go2rtc,
    voice_stream_name,
)

CHUNK_MS = 20
# OPTICNERVE_GO2RTC_AUDIO_CODEC -> (ffmpeg encoder, sample rate) of the camera backchannel.
VOICE_CODECS: Dict[str, Tuple[str, int]] = {"pcma": ("pcm_alaw", 8000), "pcmu": ("pcm_mulaw", 8000)}
# 80 ms packets give the camera enough audio per delivery to tolerate scheduling jitter.
# The Python queue still advances every 20 ms and clears immediately on interruption.
VOICE_PACKET_MS = 80
MAX_LAG_SECONDS = 0.25
LEVEL_HISTORY = 400
DEFAULT_VOICE_TAIL_SECONDS = 0.8
DEFAULT_LOCAL_TAIL_SECONDS = 0.3
VOICE_READY_TIMEOUT_SECONDS = 5.0
READY_POLL_SECONDS = 0.05
GO2RTC_TIMEOUT_SECONDS = 10
CLOSE_TIMEOUT_SECONDS = 5.0
STDERR_TAIL_LINES = 12
MIN_RATE = 8000
MAX_RATE = 48000

Clock = Callable[[], float]

# GPT-Live's silence sits at RMS 8..30 of 32768 and the voice above 300 (measured
# 2026-11-19), so a stretch opens on a clear voice frame, keeps going while frames stay above the
# breath level and ends after SPEECH_HANGOVER_MS without them; a short pre-roll keeps soft onsets.
SPEECH_START_RMS = 0.009
SPEECH_KEEP_RMS = 0.002
SPEECH_HANGOVER_MS = 500
SPEECH_PREROLL_MS = 160


class SpeechGate:
    """Cuts the live model's continuous output (voice and silence alike) into spoken stretches.

    feed() returns ("speech", turn, pcm) pieces to play and ("end", turn, b"") once a stretch is
    over. A stretch is an acoustic boundary. Only the provider can determine when a request is done.
    """

    def __init__(self, rate: int):
        self.rate = rate
        self._frame_bytes = rate * CHUNK_MS // 1000 * 2
        self._rest = b""
        self._preroll: Deque[bytes] = deque(maxlen=SPEECH_PREROLL_MS // CHUNK_MS)
        self._count = 0
        self._quiet_ms = 0
        self.turn = ""

    def feed(self, pcm: bytes) -> List[Tuple[str, str, bytes]]:
        data = self._rest + pcm
        whole = len(data) - len(data) % self._frame_bytes
        self._rest = data[whole:]
        pieces: List[Tuple[str, str, bytes]] = []
        speech = bytearray()
        for start in range(0, whole, self._frame_bytes):
            frame = data[start : start + self._frame_bytes]
            level = pcm16_rms(frame)
            if not self.turn:
                if level < SPEECH_START_RMS:
                    self._preroll.append(frame)
                    continue
                self._count += 1
                self.turn = f"speech-{self._count}"
                self._quiet_ms = 0
                speech.extend(b"".join(self._preroll))
                self._preroll.clear()
            speech.extend(frame)
            self._quiet_ms = 0 if level >= SPEECH_KEEP_RMS else self._quiet_ms + CHUNK_MS
            if self._quiet_ms >= SPEECH_HANGOVER_MS:
                pieces.append(("speech", self.turn, bytes(speech)))
                pieces.append(("end", self.turn, b""))
                speech = bytearray()
                self.turn = ""
        if speech:
            pieces.append(("speech", self.turn, bytes(speech)))
        return pieces


# ---------------------------------------------------------------------------
# PCM and G.711 A-law helpers

_ALAW_SEGMENT_ENDS = (0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF)


def _linear_to_alaw(sample: int) -> int:
    value = sample >> 3
    if value >= 0:
        mask = 0xD5
    else:
        mask = 0x55
        value = -value - 1
    for segment, end in enumerate(_ALAW_SEGMENT_ENDS):
        if value <= end:
            break
    else:
        return 0x7F ^ mask
    quantized = (value >> 1) if segment < 2 else (value >> segment)
    return ((segment << 4) | (quantized & 0x0F)) ^ mask


def _alaw_to_linear(code: int) -> int:
    code ^= 0x55
    value = (code & 0x0F) << 4
    segment = (code & 0x70) >> 4
    if segment == 0:
        value += 8
    elif segment == 1:
        value += 0x108
    else:
        value = (value + 0x108) << (segment - 1)
    return value if code & 0x80 else -value


@lru_cache(maxsize=1)
def _alaw_encode_table() -> bytes:
    # Indexed by (sample >> 3) + 4096: A-law only keeps 13 bits of a 16-bit sample.
    return bytes(_linear_to_alaw(value << 3) for value in range(-4096, 4096))


@lru_cache(maxsize=1)
def _alaw_decode_table() -> Tuple[int, ...]:
    return tuple(_alaw_to_linear(code) for code in range(256))


def pcm16_samples(pcm: bytes) -> array:
    if len(pcm) % 2:
        raise ValueError(f"PCM16 data must have an even byte length; got {len(pcm)}")
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def pcm16_bytes(samples: array) -> bytes:
    if sys.byteorder == "big":
        samples = array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def alaw_encode(pcm: bytes) -> bytes:
    """s16le PCM to G.711 A-law, one byte per sample."""
    table = _alaw_encode_table()
    return bytes(table[(sample >> 3) + 4096] for sample in pcm16_samples(pcm))


def alaw_decode(data: bytes) -> bytes:
    """G.711 A-law to s16le PCM."""
    table = _alaw_decode_table()
    return pcm16_bytes(array("h", [table[code] for code in data]))


def resample_pcm16(pcm: bytes, from_rate: int, to_rate: int) -> bytes:
    """Linear-interpolation resampler for short, band-limited clips (pet sounds, test sweeps)."""
    if from_rate <= 0 or to_rate <= 0:
        raise ValueError(f"Sample rates must be positive; got {from_rate} -> {to_rate}")
    if from_rate == to_rate:
        return pcm
    source = pcm16_samples(pcm)
    count = len(source)
    if not count:
        return b""
    length = int(count * to_rate / from_rate)
    step = from_rate / to_rate
    result = array("h", bytes(2 * length))
    last = count - 1
    for index in range(length):
        position = index * step
        left = int(position)
        if left >= last:
            result[index] = source[last]
            continue
        a = source[left]
        result[index] = int(round(a + (source[left + 1] - a) * (position - left)))
    return pcm16_bytes(result)


def mix_pcm16(base: bytes, overlay: bytes) -> bytes:
    """Sum two s16le clips sample by sample (saturating); the result is as long as the longer one."""
    first = pcm16_samples(base)
    second = pcm16_samples(overlay)
    if len(first) < len(second):
        first, second = second, first
    mixed = array("h", first)
    for index, sample in enumerate(second):
        mixed[index] = max(-32768, min(32767, mixed[index] + sample))
    return pcm16_bytes(mixed)


# ---------------------------------------------------------------------------
# Real-time pacing shared by VoiceBus and LocalSpeaker


def _validate_output(sample_rate: int, tail_seconds: float, chunk_ms: int) -> None:
    if not MIN_RATE <= sample_rate <= MAX_RATE:
        raise ConfigError(f"Output sample rate must be within {MIN_RATE}..{MAX_RATE} Hz; got {sample_rate}")
    if tail_seconds < 0:
        raise ConfigError(f"Output tail must be >= 0 seconds; got {tail_seconds}")
    if not 10 <= chunk_ms <= 100:
        raise ConfigError(f"Output chunk must be within 10..100 ms; got {chunk_ms}")


class _PacedOutput:
    """A child process fed with exactly one chunk per chunk period: queued audio, else silence.

    If the child dies or a write fails, every later call raises RuntimeError with the
    masked stderr tail; nothing restarts it.
    """

    description = "audio output"

    def _init_pacer(
        self,
        sample_rate: int,
        tail_seconds: float,
        chunk_ms: int,
        clock: Clock,
        sleep: Callable[[float], Any],
        on_render: Optional[Callable[[bytes, float], None]] = None,
    ):
        _validate_output(sample_rate, tail_seconds, chunk_ms)
        self.sample_rate = sample_rate
        self.tail_seconds = tail_seconds
        self.chunk_ms = chunk_ms
        self._chunk_bytes = sample_rate * chunk_ms // 1000 * 2
        self._chunk_seconds = self._chunk_bytes / 2 / sample_rate
        self._silence = bytes(self._chunk_bytes)
        self._clock = clock
        self._sleep = sleep
        self._on_render = on_render
        self._cond = threading.Condition()
        self._pending = bytearray()
        self._closed = False
        self._error: Optional[BaseException] = None
        self._audible_until = 0.0
        self._next_due = 0.0
        self._levels: Deque[Tuple[float, float]] = deque(maxlen=LEVEL_HISTORY)
        self._chunks_written = 0
        self._audio_chunks = 0
        self._dropped_seconds = 0.0
        self._process: Any = None
        self._stderr_lines: Deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        self._pacer: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

    def _start_process(self, cmd: List[str], popen: Callable[..., Any]) -> None:
        require_real_executable(cmd[0])  # close() must be able to stop it
        try:
            self._process = popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except FileNotFoundError as exc:
            raise missing_executable_error(cmd[0]) from exc
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="tapo-voice-stderr", daemon=True)
        self._stderr_thread.start()
        self._next_due = self._clock()
        self._pacer = threading.Thread(target=self._pace, name="tapo-voice-pacer", daemon=True)
        self._pacer.start()

    # --- public interface -------------------------------------------------------------

    def write(self, pcm: bytes) -> float:
        """Queue s16le mono PCM at sample_rate; returns the monotonic time its first sample is sent."""
        if len(pcm) % 2:
            raise ValueError(f"PCM16 data must have an even byte length; got {len(pcm)}")
        with self._cond:
            self._raise_if_failed_locked()
            starts_at = max(self._next_due, self._clock()) + len(self._pending) / 2 / self.sample_rate
            self._pending.extend(pcm)
            self._cond.notify_all()
        return starts_at

    def mix(self, pcm: bytes) -> None:
        """Overlay a sound effect on the audio about to play (or play it now when idle)."""
        if len(pcm) % 2:
            raise ValueError(f"PCM16 data must have an even byte length; got {len(pcm)}")
        with self._cond:
            self._raise_if_failed_locked()
            head = bytes(self._pending[: len(pcm)])
            self._pending[: len(head)] = mix_pcm16(head, pcm)
            self._cond.notify_all()

    def clear(self) -> float:
        """Drop every queued sample (barge-in); returns the seconds of audio dropped."""
        with self._cond:
            dropped = len(self._pending) / 2 / self.sample_rate
            self._pending.clear()
            self._dropped_seconds += dropped
            self._cond.notify_all()
        return dropped

    def pending_seconds(self) -> float:
        with self._cond:
            return len(self._pending) / 2 / self.sample_rate

    def speaking(self) -> bool:
        """True while queued audio is waiting or playing, plus tail_seconds after the last of it."""
        with self._cond:
            self._raise_if_failed_locked()
            return bool(self._pending) or self._clock() < self._audible_until

    def recent_level(self, seconds: float) -> float:
        """Loudest RMS (0..1) of the audio chunks sent during the last ``seconds``."""
        with self._cond:
            since = self._clock() - seconds
            return max((rms for sent_at, rms in self._levels if sent_at >= since), default=0.0)

    def flush(self, timeout: Optional[float] = None) -> bool:
        """Block until every queued sample was sent and its tail elapsed; False on timeout."""
        with self._cond:
            done = self._cond.wait_for(
                lambda: self._closed or self._error is not None or (not self._pending and self._clock() >= self._audible_until),
                timeout,
            )
            self._raise_if_failed_locked()
            return done

    def stats(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "output": self.description,
                "sample_rate": self.sample_rate,
                "chunk_ms": self.chunk_ms,
                "tail_seconds": self.tail_seconds,
                "chunks_written": self._chunks_written,
                "audio_seconds": round(self._audio_chunks * self._chunk_seconds, 3),
                "dropped_seconds": round(self._dropped_seconds, 3),
                "pending_seconds": round(len(self._pending) / 2 / self.sample_rate, 3),
                "running": not self._closed and self._error is None,
                "error": self._failure_locked(),
            }

    def start_playback(self) -> None:
        """Make the output heard in the room; VoiceBus attaches it to the camera, a local output always is."""
        with self._cond:
            self._raise_if_failed_locked()

    def check_playback(self) -> None:
        """RuntimeError when the output can no longer be heard (see VoiceBus)."""
        with self._cond:
            self._raise_if_failed_locked()

    def close(self) -> None:
        self._stop_pacer()
        self._stop_process()

    def __enter__(self) -> "_PacedOutput":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # --- internals ---------------------------------------------------------------------

    def _failure_locked(self) -> Optional[str]:
        if self._error is None:
            return None
        tail = " | ".join(self._stderr_lines)
        detail = f": {tail}" if tail else ""
        return mask_secret(f"{self.description} failed ({self._error}){detail}")

    def _raise_if_failed_locked(self) -> None:
        failure = self._failure_locked()
        if failure is not None:
            raise RuntimeError(failure)
        if self._closed:
            raise RuntimeError(f"{self.description} is closed")

    def _take_chunk(self) -> bytes:
        with self._cond:
            chunk = bytes(self._pending[: self._chunk_bytes])
            del self._pending[: self._chunk_bytes]
            now = self._clock()
            if chunk:
                self._audible_until = now + self._chunk_seconds + self.tail_seconds
                self._levels.append((now, pcm16_rms(chunk)))
                self._audio_chunks += 1
            self._chunks_written += 1
            self._next_due += self._chunk_seconds
            self._cond.notify_all()
        return chunk + self._silence[len(chunk) :]

    def _pace(self) -> None:
        try:
            while True:
                with self._cond:
                    if self._closed:
                        return
                    delay = self._next_due - self._clock()
                if delay > 0:
                    self._sleep(delay)
                with self._cond:
                    if self._closed:
                        return
                if self._process.poll() is not None:
                    raise RuntimeError(f"process exited with code {self._process.returncode}")
                chunk = self._take_chunk()
                sent_at = self._clock()
                self._process.stdin.write(chunk)
                self._process.stdin.flush()
                if self._on_render is not None:
                    self._on_render(chunk, sent_at)
                with self._cond:
                    # After a stall (a busy machine), resume at real time instead of bursting a backlog.
                    if self._clock() - self._next_due > MAX_LAG_SECONDS:
                        self._next_due = self._clock()
        except Exception as exc:
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def _drain_stderr(self) -> None:
        for raw in iter(self._process.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._stderr_lines.append(line)

    def _stop_pacer(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._pacer is not None:
            self._pacer.join(timeout=CLOSE_TIMEOUT_SECONDS)

    def _stop_process(self) -> None:
        if self._process is None:
            return
        if self._pacer is not None and self._pacer.is_alive():
            # The pacer is stuck writing to a child that stopped reading, and closing stdin
            # would wait behind that write: the child goes first, which ends the write.
            self._process.kill()
            self._pacer.join(timeout=CLOSE_TIMEOUT_SECONDS)
        try:
            self._process.stdin.close()
        except OSError:
            pass
        try:
            self._process.wait(timeout=CLOSE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=CLOSE_TIMEOUT_SECONDS)
        if self._process.stderr is not None:
            self._process.stderr.close()


# ---------------------------------------------------------------------------
# Camera speaker through go2rtc


def voice_codec(config: Config) -> str:
    codec = config.go2rtc_audio_codec.strip().lower()
    if codec not in VOICE_CODECS:
        raise ConfigError(
            f"The realtime voice supports OPTICNERVE_GO2RTC_AUDIO_CODEC {' or '.join(VOICE_CODECS)}; got {config.go2rtc_audio_codec!r}"
        )
    return codec


def voice_bus_command(sample_rate: int, publish_url: str, codec: str, volume: float = 1.0) -> List[str]:
    """ffmpeg reading s16le from stdin and publishing G.711 (``codec`` of VOICE_CODECS) to go2rtc.

    ``volume`` (OPTICNERVE_SPEAKER_VOLUME as 0..1) scales everything the camera plays from this voice.
    Pace the split frames: FFmpeg batches PCM input even when stdin arrives in real time.
    Without arealtime, those batches reach the camera as bursts and cause audible gaps.
    """
    encoder, rate = VOICE_CODECS[codec]
    volume_filter = "" if volume >= 1.0 else f"volume={volume:.4f},"
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-probesize",
        "32",
        "-analyzeduration",
        "0",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-i",
        "pipe:0",
        "-af",
        f"{volume_filter}aresample={rate},asetnsamples=n={rate * VOICE_PACKET_MS // 1000}:p=0,arealtime",
        "-ac",
        "1",
        "-c:a",
        encoder,
        "-f",
        "rtsp",
        "-rtsp_transport",
        "tcp",
        publish_url,
    ]


def local_speaker_command(sample_rate: int) -> List[str]:
    """ffplay playing s16le mono from stdin with minimal buffering."""
    return [
        "ffplay",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nodisp",
        "-autoexit",
        "-fflags",
        "nobuffer",
        "-probesize",
        "32",
        "-analyzeduration",
        "0",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-i",
        "-",
    ]


def go2rtc_stream_info(config: Config, name: str) -> Optional[Dict[str, Any]]:
    """go2rtc's view of one stream (producers, consumers), or None when it is not declared."""
    try:
        response = requests.get(
            f"{config.go2rtc_url}/api/streams", params={"src": name}, auth=go2rtc_auth(config), timeout=GO2RTC_TIMEOUT_SECONDS
        )
    except requests.ConnectionError as exc:
        raise go2rtc_unreachable(config, exc) from exc
    if response.status_code == 404:
        return None
    if response.status_code >= 400:
        raise go2rtc_failure(config, response)
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"go2rtc returned invalid JSON for stream {name}") from exc
    return data if isinstance(data, dict) else {}


def go2rtc_play_live(config: Config, dst: str, src: str) -> Dict[str, Any]:
    try:
        response = requests.post(
            f"{config.go2rtc_url}/api/streams",
            params={"dst": dst, "src": src},
            auth=go2rtc_auth(config),
            timeout=GO2RTC_TIMEOUT_SECONDS,
        )
    except requests.ConnectionError as exc:
        raise go2rtc_unreachable(config, exc) from exc
    if response.status_code == 401:
        raise go2rtc_failure(config, response)
    if response.status_code >= 400:
        raise RuntimeError(f"go2rtc could not play {src} on {dst} ({response.status_code}): {mask_secret(response.text[:500])}")
    try:
        data = response.json()
    except ValueError:
        return {"status": "ok"}
    return data if isinstance(data, dict) else {"status": "ok"}


def _count(info: Optional[Dict[str, Any]], key: str) -> int:
    entries = (info or {}).get(key) or []
    return len(entries) if isinstance(entries, list) else 0


def _producer_count(info: Optional[Dict[str, Any]]) -> int:
    return _count(info, "producers")


def _consumer_count(info: Optional[Dict[str, Any]]) -> int:
    return _count(info, "consumers")


class VoiceBus(_PacedOutput):
    """Live audio to the camera speaker: one ffmpeg RTSP publisher and one go2rtc playback.

    The publisher starts in the constructor, so a missing stream or a second session fails
    before anything waits; the camera plays it only after start_playback().
    """

    def __init__(
        self,
        config: Config,
        stream_name: Optional[str] = None,
        sample_rate: int = 24000,
        *,
        tail_seconds: float = DEFAULT_VOICE_TAIL_SECONDS,
        rtsp_port: int = GO2RTC_RTSP_PORT,
        chunk_ms: int = CHUNK_MS,
        ready_timeout: float = VOICE_READY_TIMEOUT_SECONDS,
        on_render: Optional[Callable[[bytes, float], None]] = None,
        popen: Callable[..., Any] = subprocess.Popen,
        clock: Clock = time.monotonic,
        sleep: Callable[[float], Any] = time.sleep,
    ):
        self._init_pacer(sample_rate, tail_seconds, chunk_ms, clock, sleep, on_render)
        self._playing = False
        from ..devices import speaker_config

        config = speaker_config(config)
        self.config = config
        self.ready_timeout = ready_timeout
        self.codec = voice_codec(config)
        self.stream_name = (stream_name or config.go2rtc_stream).strip()
        if not self.stream_name:
            raise ConfigError("Missing OPTICNERVE_GO2RTC_STREAM")
        if not is_loopback_url(config.go2rtc_url):
            raise ConfigError(
                f"The realtime voice publishes to go2rtc on this machine, but OPTICNERVE_GO2RTC_URL is {config.go2rtc_url}"
            )
        self.voice_stream = voice_stream_name(self.stream_name)
        self.publish_url = f"rtsp://127.0.0.1:{rtsp_port}/{self.voice_stream}"
        self.description = f"voice publisher to go2rtc stream {self.voice_stream}"
        info = go2rtc_stream_info(config, self.voice_stream)
        if info is None:
            raise ConfigError(f"go2rtc has no stream '{self.voice_stream}' for the realtime voice. {self._missing_stream_fix()}")
        if _producer_count(info):
            raise RuntimeError(f"Another voice publisher is already streaming to go2rtc stream '{self.voice_stream}'")
        self._start_process(voice_bus_command(sample_rate, self.publish_url, self.codec, config.speaker_volume), popen)
        try:
            self._wait_until(_producer_count, f"ffmpeg did not start publishing to {self.publish_url}")
        except BaseException:
            self._stop_pacer()
            self._stop_process()
            raise

    def _missing_stream_fix(self) -> str:
        if self.stream_name == self.config.go2rtc_stream:
            return f"Rewrite its config and restart it: {cli_name()} go2rtc stop && {cli_name()} go2rtc start"
        # write_go2rtc_config only declares the voice streams of the cameras' own go2rtc streams.
        return (
            f"opticnerve only manages each camera's own go2rtc stream (this camera's is "
            f"{self.config.go2rtc_stream}): declare an empty stream '{self.voice_stream}:' in the go2rtc config that "
            f"serves '{self.stream_name}'"
        )

    def _wait_until(self, ready: Callable[[Optional[Dict[str, Any]]], int], failure: str) -> None:
        """Poll go2rtc's view of the voice stream until ready(info) is true, for at most ready_timeout."""
        deadline = self._clock() + self.ready_timeout
        while True:
            with self._cond:
                self._raise_if_failed_locked()
            if ready(go2rtc_stream_info(self.config, self.voice_stream)):
                return
            if self._clock() >= deadline:
                with self._cond:
                    tail = " | ".join(self._stderr_lines)
                detail = f": {mask_secret(tail)}" if tail else ""
                raise RuntimeError(f"{failure} within {self.ready_timeout:g}s{detail}")
            time.sleep(READY_POLL_SECONDS)

    def start_playback(self) -> None:
        """Play the live voice on the camera speaker; returns once go2rtc pulls it."""
        super().start_playback()
        if self._playing:
            raise RuntimeError(f"The live voice already plays on go2rtc stream '{self.stream_name}'")
        go2rtc_play_live(self.config, self.stream_name, self.publish_url)
        self._playing = True
        self._wait_until(_consumer_count, f"go2rtc did not start playing {self.voice_stream} on {self.stream_name}")

    @property
    def playing(self) -> bool:
        return self._playing

    def stop_playback(self) -> None:
        """Detach the live voice from the camera speaker; the publisher keeps running and start_playback() may follow."""
        with self._cond:
            self._raise_if_failed_locked()
        if not self._playing:
            raise RuntimeError(f"The live voice does not play on go2rtc stream '{self.stream_name}'")
        self._playing = False
        stop_audio_go2rtc(self.config, self.stream_name)

    def check_playback(self) -> None:
        """RuntimeError when the camera no longer plays the live voice; nothing re-attaches it."""
        super().check_playback()
        if not self._playing:
            raise RuntimeError("VoiceBus.check_playback() needs start_playback() first")
        info = go2rtc_stream_info(self.config, self.voice_stream)
        if info is None:
            raise RuntimeError(f"go2rtc no longer has stream '{self.voice_stream}'; was it restarted?")
        if not _producer_count(info):
            raise RuntimeError(f"ffmpeg no longer publishes to go2rtc stream '{self.voice_stream}'")
        if not _consumer_count(info):
            raise RuntimeError(
                f"The camera speaker stopped playing the live voice: something else played on go2rtc stream "
                f"'{self.stream_name}' (a sound, say, the pet or an MCP agent). Nothing else may use the speaker "
                "during a realtime conversation"
            )

    def close(self) -> None:
        """Stop the live playback on the camera, then the pacer and the ffmpeg publisher."""
        self._stop_pacer()
        try:
            if self._playing:
                self._playing = False
                stop_audio_go2rtc(self.config, self.stream_name)
        finally:
            self._stop_process()


class LocalSpeaker(_PacedOutput):
    """Same interface as VoiceBus over one persistent ffplay on this computer's speaker."""

    description = "local ffplay speaker"

    def __init__(
        self,
        sample_rate: int = 24000,
        *,
        tail_seconds: float = DEFAULT_LOCAL_TAIL_SECONDS,
        chunk_ms: int = CHUNK_MS,
        on_render: Optional[Callable[[bytes, float], None]] = None,
        popen: Callable[..., Any] = subprocess.Popen,
        clock: Clock = time.monotonic,
        sleep: Callable[[float], Any] = time.sleep,
    ):
        self._init_pacer(sample_rate, tail_seconds, chunk_ms, clock, sleep, on_render)
        self._start_process(local_speaker_command(sample_rate), popen)


def sweep_pcm(sample_rate: int, seconds: float, start_hz: float, end_hz: float, amplitude: float) -> bytes:
    """Logarithmic sine sweep with 10 ms fades: a sharp cross-correlation peak inside the telephone band."""
    count = int(sample_rate * seconds)
    ratio = end_hz / start_hz
    fade = max(1, int(sample_rate * 0.01))
    samples = array("h", bytes(2 * count))
    for index in range(count):
        t = index / sample_rate
        phase = 2.0 * math.pi * start_hz * seconds / math.log(ratio) * (ratio ** (t / seconds) - 1.0)
        envelope = min(1.0, index / fade, (count - 1 - index) / fade)
        samples[index] = int(32767 * amplitude * envelope * math.sin(phase))
    return pcm16_bytes(samples)
