"""Bounded PCM audio between a phone and the existing realtime session."""

from __future__ import annotations

import asyncio
import queue
import struct
import threading
import time
from collections import deque
from contextlib import contextmanager

from ..body import pcm16_rms
from ..realtime.audio import mix_pcm16
from ..realtime.tools import scale_pcm16

MIC_PACKET = 1
SPEAKER_PACKET = 2
# Providers can synthesize a long reply much faster than it is spoken. This queue
# stays on the server; the phone receives paced audio and holds only a small buffer.
MAX_BUFFER_SECONDS = 120
LAG_RESET_SECONDS = 0.5
# The phone itself ends the voice when four seconds of microphone audio wait to be uploaded.
MIC_SILENCE_SECONDS = 3.0
# The audio one voice period can deliver to the phone in one epoch (a day, far above any time limit).
MAX_RECEIVED_MS = 86_400_000


class PhoneMicrophone:
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.ended = False
        self._subscribers: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._level = 0.0
        self._last_audio = time.monotonic()
        self._failure: RuntimeError | None = None
        self.chunks = 0

    def arm(self):
        """The phone confirmed its audio: the silence check counts from now, not from the voice's setup."""
        with self._lock:
            self._last_audio = time.monotonic()

    def subscribe(self, maxsize=200):
        subscriber = queue.Queue(maxsize=maxsize)
        with self._lock:
            if self.ended:
                subscriber.put_nowait(None)
            else:
                self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber):
        with self._lock:
            self._subscribers.remove(subscriber)

    def feed(self, pcm: bytes):
        if not pcm or len(pcm) % 2 or len(pcm) > self.sample_rate // 5:
            raise ValueError("Phone audio must contain at most 100 ms of mono PCM16")
        now = time.monotonic()
        level = pcm16_rms(pcm)
        with self._lock:
            if self.ended:
                raise RuntimeError("Phone microphone is closed")
            if self._failure is not None:
                # The voice is ending (level() reports it); this audio belongs to no conversation.
                return
            self._last_audio, self._level = now, level
            self.chunks += 1
            for subscriber in self._subscribers:
                try:
                    subscriber.put_nowait((now, pcm, level))
                except queue.Full:
                    # A burst after a cellular stall ends only the voice: the camera session keeps going.
                    self._failure = RuntimeError("Phone audio processing cannot keep up; the voice was stopped")
                    return

    def fail(self, error: RuntimeError):
        with self._lock:
            self._failure = error

    def level(self):
        """The latest level; raises when the microphone audio failed or stopped arriving."""
        with self._lock:
            if self._failure is not None:
                raise self._failure
            if not self.ended and time.monotonic() - self._last_audio > MIC_SILENCE_SECONDS:
                raise RuntimeError("Phone stopped sending microphone audio")
            return self._level

    def close(self):
        with self._lock:
            self.ended = True
            for subscriber in self._subscribers:
                # Closing must wake the reader even if its queue is full.
                try:
                    if subscriber.full():
                        subscriber.get_nowait()
                except queue.Empty:
                    pass  # The consumer removed the last item while we were closing.
                subscriber.put_nowait(None)


class PhoneSpeaker:
    """20 ms paced packets, with epochs so interruption discards old buffered audio. ``volume``
    (live.VoiceVolume) softens what is written from then on, below the phone's own volume."""

    def __init__(self, sample_rate: int, volume=None):
        self.sample_rate = sample_rate
        self.volume = volume
        self._condition = threading.Condition()
        self._pending = bytearray()
        self._epoch = 0
        self._sent_epoch = 0
        self._audible_until = 0.0
        self._closed = False
        self._failure: BaseException | None = None
        self._levels = deque(maxlen=150)
        self._sent_seconds = 0.0
        # Audio of the current epoch sent to the phone: what its reports have not received yet is in transit.
        self._epoch_sent_seconds = 0.0
        self._dropped_seconds = 0.0
        self._maximum_lag = 0.0
        self._stalls = 0
        self._routed = False
        self._phrase_pending = None

    def _check(self):
        if self._failure is not None:
            raise RuntimeError(f"Phone speaker failed: {self._failure}") from self._failure
        if self._closed:
            raise RuntimeError("Phone speaker is closed")

    def _scaled(self, pcm: bytes) -> bytes:
        gain = 1.0 if self.volume is None else self.volume.gain
        return pcm if gain >= 1.0 else scale_pcm16(pcm, gain)

    def write(self, pcm: bytes) -> float:
        if len(pcm) % 2:
            raise ValueError("Phone speaker needs PCM16")
        pcm = self._scaled(pcm)
        with self._condition:
            self._check()
            if len(self._pending) + len(pcm) > self.sample_rate * 2 * MAX_BUFFER_SECONDS:
                raise RuntimeError("Generated speech exceeded the two-minute server playback buffer")
            starts = time.monotonic() + len(self._pending) / 2 / self.sample_rate
            self._pending.extend(pcm)
            return starts

    def mix(self, pcm: bytes):
        pcm = self._scaled(pcm)
        with self._condition:
            self._check()
            if len(pcm) > self.sample_rate * 2 * MAX_BUFFER_SECONDS:
                raise ValueError("Phone sound is longer than the output buffer")
            length = min(len(self._pending), len(pcm))
            self._pending[:length] = mix_pcm16(bytes(self._pending[:length]), pcm)

    def clear(self) -> float:
        with self._condition:
            dropped = self.pending_seconds()
            self._pending.clear()
            self._epoch = (self._epoch + 1) & 0xFFFFFFFF
            self._phrase_pending = None
            self._audible_until = 0
            self._dropped_seconds += dropped
            self._condition.notify_all()
            return dropped

    def pending_seconds(self) -> float:
        with self._condition:
            return len(self._pending) / 2 / self.sample_rate

    def speaking(self) -> bool:
        with self._condition:
            self._check()
            return self._phrase_pending is not None or self._playing()

    def _playing(self) -> bool:
        return self._routed or bool(self._pending) or time.monotonic() < self._audible_until

    @contextmanager
    def pending_phrase(self):
        """Cancellation starts before synthesis, while ordinary audio can still drain."""
        with self._condition:
            self._check()
            if self._phrase_pending is not None:
                raise RuntimeError("Another routed phrase is pending")
            ticket = self._phrase_pending = object()
            epoch = self._epoch
        try:
            yield epoch
        finally:
            with self._condition:
                if self._phrase_pending is ticket:
                    self._phrase_pending = None

    def epoch(self) -> int:
        with self._condition:
            self._check()
            return self._epoch

    def phrase_active(self) -> bool:
        with self._condition:
            return self._phrase_pending is not None

    @contextmanager
    def routed_phrase(self, epoch: int, pcm: bytes):
        with self._condition:
            self._check()
            if self._routed or epoch != self._epoch:
                raise RuntimeError("The routed phrase was interrupted or another one is active")
            self._routed = True
            pcm = self._scaled(pcm)
            self._levels.append((time.monotonic(), pcm16_rms(pcm)))
        try:
            yield pcm
        finally:
            with self._condition:
                self._routed = False
                self._condition.notify_all()

    def recent_level(self, seconds: float) -> float:
        with self._condition:
            since = time.monotonic() - seconds
            return max((level for stamp, level in self._levels if stamp >= since), default=0.0)

    def playback(self, epoch: int, queued_ms: float, received_ms: float):
        """A phone report: the audio it still holds, and how much of this epoch it has received."""
        for value, limit in ((queued_ms, 10000), (received_ms, MAX_RECEIVED_MS)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= limit:
                raise ValueError("Invalid phone playback report")
        with self._condition:
            if epoch == self._epoch:
                # Packets sent after the phone wrote its report are still on their way to it.
                in_flight = max(0.0, self._epoch_sent_seconds - received_ms / 1000)
                self._audible_until = time.monotonic() + queued_ms / 1000 + in_flight
                self._condition.notify_all()

    def start_playback(self):
        self.check_playback()

    def check_playback(self):
        with self._condition:
            self._check()

    def flush(self, timeout=None) -> bool:
        deadline = time.monotonic() + (timeout if timeout is not None else MAX_BUFFER_SECONDS + 1)
        with self._condition:
            self._check()
            while self._playing():
                self._check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(min(remaining, 0.05))
            return True

    async def pump(self, send):
        chunk_bytes = self.sample_rate * 2 // 50
        next_packet = None
        try:
            while not self._closed:
                with self._condition:
                    epoch = self._epoch
                    changed = epoch != self._sent_epoch
                    self._sent_epoch = epoch
                    if changed:
                        self._epoch_sent_seconds = 0.0
                    pcm = b"" if self._routed else bytes(self._pending[:chunk_bytes])
                    if pcm:
                        del self._pending[:chunk_bytes]
                if changed:
                    await send({"type": "clear", "epoch": epoch})
                if pcm:
                    now = time.monotonic()
                    if next_packet is None:
                        next_packet = now
                    lag = max(0, now - next_packet)
                    self._maximum_lag = max(self._maximum_lag, lag)
                    # A stalled link delays speech but loses none of it. Pace on from now instead of
                    # catching up, so the phone never receives the stall as a burst it cannot buffer.
                    if lag > LAG_RESET_SECONDS:
                        next_packet = now
                        self._stalls += 1
                    await send(struct.pack("<BI", SPEAKER_PACKET, epoch) + pcm)
                    with self._condition:
                        now = time.monotonic()
                        self._levels.append((now, pcm16_rms(pcm)))
                        self._audible_until = max(self._audible_until, now + 0.12)
                        self._sent_seconds += len(pcm) / 2 / self.sample_rate
                        if epoch == self._epoch:
                            self._epoch_sent_seconds += len(pcm) / 2 / self.sample_rate
                    next_packet += len(pcm) / 2 / self.sample_rate
                    await asyncio.sleep(max(0, next_packet - time.monotonic()))
                else:
                    # There is no playback deadline while the provider has no audio to play.
                    next_packet = None
                    await asyncio.sleep(0.02)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._failure = exc
            raise
        finally:
            with self._condition:
                self._condition.notify_all()

    def stats(self):
        return {
            "output": "phone",
            "audio_seconds": round(self._sent_seconds, 3),
            "dropped_seconds": round(self._dropped_seconds, 3),
            "maximum_transport_lag_ms": round(self._maximum_lag * 1000, 1),
            "transport_stalls": self._stalls,
        }

    def close(self):
        with self._condition:
            self._closed = True
            self._pending.clear()
            self._condition.notify_all()
