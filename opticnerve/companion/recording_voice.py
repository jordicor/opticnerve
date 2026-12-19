"""Local microphone admission during native recording."""

from __future__ import annotations

import asyncio
import time

from ..pet.senses import AudioSense, AudioSettings


def stable_recording(state: dict | None) -> bool | None:
    if not state or type(state.get("recording")) is not bool:
        return None
    if not state["recording"] and (state.get("transitioning") or state.get("storing")):
        return None
    return state["recording"]


class RecordingState:
    def __init__(self):
        self.active: bool | None = None
        self.changed_at = 0.0
        self.generation = 0
        self.changed = asyncio.Event()
        self._latest_observation = 0.0

    def observe(self, recording: bool | None, started: float) -> None:
        if recording is None or started < self._latest_observation:
            return
        self._latest_observation = started
        if recording != self.active:
            self.active = recording
            self.changed_at = time.monotonic()
            self.generation += 1
            self.changed.set()
            self.changed = asyncio.Event()


class RecordingPhrase:
    """Check a phrase onset once. A rejected phrase stays rejected until a real pause."""

    pause_seconds = 0.6
    prefix_seconds = 1.5
    max_seconds = 30

    def __init__(self, rate: int):
        self.rate = rate
        self.sense = AudioSense(AudioSettings())
        self.samples = 0
        self.admitted_samples = 0
        self.quiet_samples = 0
        self.ready = False
        self.prefix: list[bytes] = []
        self.prefix_samples = 0

    def _observe(self, pcm: bytes, rms: float) -> bool:
        samples = len(pcm) // 2
        self.samples += samples
        self.sense.process(self.samples / self.rate, rms)
        voiced = rms > max(self.sense.settings.voice_abs, self.sense.settings.voice_factor * self.sense.floor)
        self.quiet_samples = 0 if voiced else self.quiet_samples + samples
        return voiced

    def feed(self, pcm: bytes, rms: float) -> list[bytes] | None:
        voiced = self._observe(pcm, rms)
        if self.ready and (voiced or self.prefix):
            self.prefix.append(pcm)
            self.prefix_samples += len(pcm) // 2
        pause = self.ended
        complete = self.prefix and (self.prefix_samples >= self.prefix_seconds * self.rate or pause)
        if complete:
            prefix, self.prefix = self.prefix, []
            self.admitted_samples = self.prefix_samples
            self.prefix_samples = 0
            self.ready = pause
            return prefix
        if pause:
            self.ready = True
        return None

    def observe_pause(self, pcm: bytes, rms: float) -> None:
        """Track quiet after a challenge without admitting or retaining REC narration."""
        self._observe(pcm, rms)
        self.ready = self.ended

    @property
    def ended(self) -> bool:
        return self.quiet_samples >= self.pause_seconds * self.rate or self.admitted_samples >= self.max_seconds * self.rate

    def continue_input(self, pcm: bytes, rms: float) -> bool:
        """Measure the remaining authorized phrase, bounded even if noise obscures its end."""
        self.admitted_samples += len(pcm) // 2
        return self._observe(pcm, rms)
