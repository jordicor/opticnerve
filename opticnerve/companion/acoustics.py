"""Recording diagnostics from the active phone audio path, without a cloud audio model."""

from __future__ import annotations

import math
import queue
import threading
import time

from ..errors import ConfigError

BASELINE_SECONDS = 300


def analyze_pcm(pcm: bytes, sample_rate: int) -> dict:
    """Measure mono PCM16, not calibrated sound pressure or speech intelligibility."""
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 48000 or sample_rate % 10:
        raise ConfigError("Audio analysis needs a supported sample rate within 8000..48000 Hz")
    if not pcm or len(pcm) % 2 or not sample_rate * 2 <= len(pcm) <= sample_rate * 2 * 60:
        raise ConfigError("Audio analysis needs 1..60 seconds of mono PCM16")
    try:
        import numpy as np
    except ImportError as exc:
        from ..proc import uv_sync_hint

        raise ConfigError(f"Audio analysis needs numpy. Install: {uv_sync_hint('companion')}") from exc

    raw = np.frombuffer(pcm, dtype="<i2")
    if np.max(raw) == np.min(raw):
        raise ConfigError("The input is a constant digital value; check the microphone instead of calling the room quiet")
    samples = raw.astype(np.float64) / 32768.0

    def db(value):
        return 20 * np.log10(np.maximum(value, 1e-6))

    window = sample_rate // 10
    frames = samples[: len(samples) // window * window].reshape(-1, window)
    levels = db(np.sqrt(np.mean(frames * frames, axis=1)))
    p10, median, p90 = (float(value) for value in np.percentile(levels, [10, 50, 90]))
    elevated = levels >= p10 + 10
    bursts = int(np.count_nonzero(elevated & ~np.r_[False, elevated[:-1]]))

    # Average overlapping spectra. These bands describe the received signal, not its sound source.
    size = 4096
    spectra = np.lib.stride_tricks.sliding_window_view(samples, size)[:: size // 2]
    centered = spectra - np.mean(spectra, axis=1, keepdims=True)
    power = np.mean(np.abs(np.fft.rfft(centered * np.hanning(size), axis=1)) ** 2, axis=0)
    frequencies = np.fft.rfftfreq(size, 1 / sample_rate)
    audible = frequencies >= 20
    total = float(np.sum(power[audible]))
    bands = []
    for low, high in ((20, 80), (80, 250), (250, 2000), (2000, 4000), (4000, sample_rate / 2)):
        high = min(high, sample_rate / 2)
        if high <= low:
            continue
        selected = (frequencies >= low) & ((frequencies < high) | ((high == sample_rate / 2) & (frequencies == high)))
        bands.append(
            {
                "low_hz": low,
                "high_hz": high,
                "energy_percent": round(float(np.sum(power[selected])) / total * 100, 1) if total else 0.0,
            }
        )
    strongest = float(frequencies[audible][np.argmax(power[audible])]) if total else None
    return {
        "duration_seconds": round(len(samples) / sample_rate, 3),
        "sample_rate_hz": sample_rate,
        "rms_dbfs": round(float(db(np.sqrt(np.mean(samples * samples)))), 1),
        "sample_peak_dbfs": round(float(db(np.max(np.abs(samples)))), 1),
        "full_scale_sample_percent": round(float(np.mean((raw == -32768) | (raw == 32767))) * 100, 4),
        "level_window_ms": 100,
        "level_p10_dbfs": round(p10, 1),
        "level_median_dbfs": round(median, 1),
        "level_p90_dbfs": round(p90, 1),
        "level_spread_db": round(p90 - p10, 1),
        "constant_window_percent": round(float(np.mean(np.ptp(frames, axis=1) == 0)) * 100, 1),
        "quiet_percentile_at_measurement_floor": p10 <= -120,
        "bursts_above_p10_plus_10_db": bursts,
        "time_above_p10_plus_10_db_percent": round(float(np.mean(elevated)) * 100, 1),
        "bands": bands,
        "strongest_frequency_hz": round(strongest, 1) if strongest is not None else None,
        "frequency_resolution_hz": round(sample_rate / size, 2),
        "level_floor_dbfs": -120,
    }


def input_signature(status: dict) -> dict:
    """Use the recorder's actual input and configuration revision, not the selected speaker."""
    value = status.get("input")
    if not isinstance(value, dict) or set(value) != {
        "kind",
        "device_id",
        "generation",
        "sample_rate_hz",
        "device_sample_rate_hz",
        "source",
        "echo_cancellation_enabled",
        "effective_source",
        "client_effects",
        "device_effects",
    }:
        raise ConfigError("The phone did not report its actual microphone; update Companion before checking audio")
    if value["kind"] not in {"phone", "bluetooth", "wired", "usb", "other"} or value["source"] not in {
        "voice_communication",
        "voice_recognition",
    }:
        raise ConfigError("The phone reported an unsupported microphone path")
    if not isinstance(value["echo_cancellation_enabled"], bool):
        raise ConfigError("The phone did not report its echo cancellation state")
    if not isinstance(value["effective_source"], str) or not 1 <= len(value["effective_source"]) <= 40:
        raise ConfigError("The phone did not report its effective audio source")
    for key in ("client_effects", "device_effects"):
        if (
            not isinstance(value[key], list)
            or len(value[key]) > 32
            or any(not isinstance(item, str) or not 1 <= len(item) <= 80 for item in value[key])
        ):
            raise ConfigError("The phone reported invalid audio effects")
    for key in ("device_id", "generation", "sample_rate_hz", "device_sample_rate_hz"):
        if type(value[key]) is not int or value[key] < (0 if key == "generation" else 1):
            raise ConfigError("The phone reported invalid microphone metadata")
    return dict(value)


class AudioCheck:
    """One bounded check at a time. PCM stays in RAM; only measurements reach the model."""

    def __init__(self, mic, out, input_barrier, select_input):
        self.mic, self.out, self.input_barrier = mic, out, input_barrier
        self.select_input = select_input
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._active = threading.Event()
        self._discard_until = -math.inf
        self._baseline = None

    def discards(self, captured: float) -> bool:
        # Also discard chunks queued by the normal voice pump just before the check finished.
        return self._active.is_set() or captured <= self._discard_until

    def close(self):
        self._closed.set()
        self._baseline = None

    def _check_open(self):
        if self._closed.is_set():
            raise ConfigError("The audio check was canceled because the conversation ended")
        self.mic.level()

    def run(self, args: dict) -> dict:
        phase = args.get("phase")
        microphone = args.get("microphone", "phone")
        seconds = args.get("seconds", 30 if phase == "ambient" else 10)
        choices = {"ambient": (30, 60), "speech": (10, 15)}
        if (
            set(args) - {"phase", "seconds", "microphone"}
            or not isinstance(phase, str)
            or phase not in choices
            or type(seconds) is not int
            or seconds not in choices[phase]
            or microphone not in ("phone", "conversation")
        ):
            raise ConfigError("Audio check needs phase ambient (30 or 60 seconds) or speech (10 or 15 seconds)")
        if not self._lock.acquire(blocking=False):
            raise ConfigError("An audio check is already running")
        subscriber = None
        measurement_attempted = False
        try:
            self._check_open()
            baseline = self._baseline
            expected = "voice_recognition" if microphone == "phone" else "voice_communication"
            if phase == "speech" and (
                baseline is None or time.monotonic() - baseline[0] > BASELINE_SECONDS or baseline[1]["source"] != expected
            ):
                raise ConfigError("Measure the background first with the same microphone; its reference lasts five minutes")
            self._active.set()
            if phase == "ambient":
                self._baseline = None
            # A short spoken explanation may still be playing when the model calls its tool.
            deadline = time.monotonic() + 12
            while self.out.speaking():
                self._check_open()
                if time.monotonic() >= deadline:
                    raise ConfigError("The assistant is still speaking; wait for it to finish before checking audio")
                self._closed.wait(0.05)
            self._check_open()
            if microphone == "phone":
                measurement_attempted = True
                self.select_input(True)
            self._closed.wait(0.5)
            self._check_open()
            # Android answers only after sending fresh PCM on the same ordered connection. Earlier
            # upload backlog must have reached the server before this reply, so it cannot enter the sample.
            source = input_signature(self.input_barrier())
            if source["source"] != expected or (microphone == "phone" and source["kind"] != "phone"):
                raise ConfigError("Android did not confirm the requested measurement microphone")
            if source["sample_rate_hz"] != self.mic.sample_rate:
                raise ConfigError("The phone microphone format changed; start a new conversation")
            if phase == "speech" and (
                baseline is None or time.monotonic() - baseline[0] > BASELINE_SECONDS or not self._same_input(baseline[1], source)
            ):
                raise ConfigError("Measure the background first with the same microphone; its reference lasts five minutes")
            subscriber = self.mic.subscribe(maxsize=200)
            pcm = bytearray()
            target = seconds * self.mic.sample_rate * 2
            deadline = time.monotonic() + seconds + 4
            while len(pcm) < target:
                self._check_open()
                if self.out.speaking():
                    raise ConfigError("Assistant playback contaminated the audio check; no result was accepted")
                if time.monotonic() >= deadline:
                    raise RuntimeError("The microphone did not deliver the full audio check in time")
                try:
                    item = subscriber.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    raise RuntimeError("The microphone closed during the audio check")
                if self.out.speaking():
                    raise ConfigError("Assistant playback contaminated the audio check; no result was accepted")
                captured, chunk, _ = item
                if time.monotonic() - captured > 0.5:
                    raise RuntimeError("Microphone audio processing fell behind during the check")
                pcm.extend(chunk[: target - len(pcm)])
            # No more PCM is needed. A slow final RPC or FFT must not fill this diagnostic queue
            # and terminate an otherwise healthy conversation microphone.
            self.mic.unsubscribe(subscriber)
            subscriber = None
            if input_signature(self.input_barrier()) != source:
                raise ConfigError("The microphone or its processing changed during the check; no result was accepted")
            self._check_open()
            analysis_started = time.perf_counter()
            metrics = analyze_pcm(bytes(pcm), self.mic.sample_rate)
            analysis_ms = (time.perf_counter() - analysis_started) * 1000
            self._check_open()
            result = {
                "phase": phase,
                "input": source,
                "metrics": metrics,
                "analysis_ms": round(analysis_ms, 2),
                "calibrated_spl": False,
                "processing": (
                    "Phone measurement uses Android VOICE_RECOGNITION without app-enabled audio effects. Android documents this source without AGC/noise suppression, but hardware processing may remain; this is not calibrated SPL or guaranteed UNPROCESSED input."
                    if microphone == "phone"
                    else "Communication audio: echo cancellation state is reported in input; automatic gain, noise suppression, and device processing may also affect the signal."
                ),
                "scope": "This microphone path only, not the Pocket recording microphone or another recording app. No sound-source classification or intelligibility test was performed.",
            }
            warnings = []
            if metrics["constant_window_percent"] or metrics["quiet_percentile_at_measurement_floor"]:
                warnings.append(
                    "The signal has flat or digitally floor-limited windows. Muting, suppression, or a capture problem may hide the background; do not interpret these windows as a silent environment."
                )
            if source["source"] != source["effective_source"] or (
                microphone == "phone" and (source["client_effects"] or source["device_effects"])
            ):
                warnings.append(
                    "Android reports a different effective source or audio effects. The requested source alone does not establish unprocessed or suppression-free audio; use the effective_source and effects fields."
                )
            if warnings:
                result["input_warning"] = " ".join(warnings)
            if phase == "ambient":
                self._baseline = (time.monotonic(), source, metrics)
            else:
                result["background"] = baseline[2]
                result["recorded_level_difference_db"] = round(metrics["rms_dbfs"] - baseline[2]["rms_dbfs"], 1)
                result["comparison"] = (
                    "Prompted speech plus background versus the earlier background sample. This is not isolated voice SNR: speech presence, unchanged gain, and unchanged surroundings are not verified."
                )
            return result
        finally:
            try:
                if subscriber is not None:
                    self.mic.unsubscribe(subscriber)
                if measurement_attempted:
                    try:
                        self.select_input(False)
                        restored = input_signature(self.input_barrier())
                        if restored["source"] != "voice_communication":
                            raise RuntimeError("The phone did not restore its conversation microphone")
                    except Exception as exc:
                        error = RuntimeError(f"Restoring the conversation microphone failed; the voice was stopped: {exc}")
                        self.mic.fail(error)
                        raise error from exc
            finally:
                if self._closed.is_set():
                    self._baseline = None
                if self._active.is_set():
                    self._discard_until = time.monotonic()
                    self._active.clear()
                self._lock.release()

    @staticmethod
    def _same_input(before: dict, after: dict) -> bool:
        # The dedicated recorder is opened for each sample; its configuration revision is local to
        # that recorder. Within one sample all fields must still match exactly. The communication
        # recorder persists, so a route/configuration change invalidates its background reference.
        if before["source"] == after["source"] == "voice_recognition":
            return {k: v for k, v in before.items() if k != "generation"} == {k: v for k, v in after.items() if k != "generation"}
        return before == after
