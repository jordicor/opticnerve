"""Optional microphone cleanup, driven by the PCM actually sent to the speaker."""

from __future__ import annotations

import ctypes as ct
import json
import os
import sys
import threading
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any

from .. import paths
from ..errors import ConfigError
from ..files import write_atomic
from ..proc import uv_sync_hint

MODES = ("off", "aec-nvidia")
SETTINGS_FILE = "audio-processing.json"
SUPPORTED_RATES = (8000, 16000, 24000)


def processing_mode(camera: str, override: str | None = None) -> str:
    path = paths.camera_runtime_file(SETTINGS_FILE, camera)
    mode = override
    if mode is None:
        if not path.exists():
            return "off"
        try:
            mode = json.loads(path.read_text(encoding="utf-8"))["mode"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"Invalid audio processing settings: {path}") from exc
    if mode not in MODES:
        raise ConfigError(f"Audio processing must be one of {', '.join(MODES)}; got {mode!r}")
    return mode


def save_processing_mode(camera: str, mode: str) -> None:
    processing_mode(camera, mode)
    write_atomic(paths.camera_runtime_file(SETTINGS_FILE, camera), json.dumps({"mode": mode}).encode("utf-8"))


def create_processor(mode: str, provider: Any, gain: float) -> MicrophoneProcessor | None:
    if mode == "off":
        return None
    if mode != "aec-nvidia":
        raise ConfigError(f"Unknown audio processing mode: {mode!r}")
    if provider.name == "gemini" and provider.input_rate == 16000:
        return MicrophoneProcessor(provider.output_rate, gain, capture_rate=provider.input_rate)
    if provider.name == "openai-live" and provider.input_rate in SUPPORTED_RATES:
        return MicrophoneProcessor(provider.output_rate, gain, capture_rate=provider.input_rate)
    raise ConfigError(
        "aec-nvidia requires Gemini at 16 kHz or OpenAI GPT-Live at 8/16/24 kHz; select --audio-processing off for this provider"
    )


class _FixedRateConverter:
    """Continuous PyAV resampler emitting exact 20 ms int16 mono frames without cumulative drift."""

    def __init__(self, in_rate: int, out_rate: int):
        try:
            import av
            import numpy as np
        except ImportError as exc:
            raise ConfigError(f"Missing AEC dependencies. Install them: {uv_sync_hint('audio-processing')}") from exc
        self.av, self.np = av, np
        self.in_rate, self.out_rate = in_rate, out_rate
        self.in_samples = in_rate // 50
        self.out_samples = out_rate // 50
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=out_rate)
        self.pts = 0
        self.buffer = np.empty(0, np.int16)
        self._primed = False

    def convert(self, pcm: bytes) -> bytes:
        samples = self.np.frombuffer(pcm, "<i2")
        if len(samples) != self.in_samples:
            raise RuntimeError(f"Expected complete 20 ms PCM frames at {self.in_rate} Hz")
        frame = self.av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.in_rate
        frame.pts, frame.time_base = self.pts, Fraction(1, self.in_rate)
        self.pts += self.in_samples
        pieces = [converted.to_ndarray().reshape(-1).copy() for converted in self.resampler.resample(frame)]
        out = self.np.concatenate(pieces) if pieces else self.np.empty(0, self.np.int16)
        if not self._primed:
            self._primed = True
            if len(out) < self.out_samples:
                # Pad the FIR filter's constant startup latency once so every 20 ms call emits exactly 20 ms.
                out = self.np.concatenate([self.np.zeros(self.out_samples - len(out), self.np.int16), out])
        self.buffer = self.np.concatenate([self.buffer, out]) if len(self.buffer) else out
        if len(self.buffer) < self.out_samples:
            pad = self.np.zeros(self.out_samples - len(self.buffer), self.np.int16)
            chunk = self.np.concatenate([self.buffer, pad])
            self.buffer = self.np.empty(0, self.np.int16)
        else:
            chunk, self.buffer = self.buffer[: self.out_samples], self.buffer[self.out_samples :]
        return chunk.astype("<i2", copy=False).tobytes()


class SpeechActivity:
    """Standard WebRTC speech detection with a short onset and conversational pauses."""

    onset_ms = 200

    def __init__(self, rate: int = 16000):
        try:
            import webrtcvad
        except ImportError as exc:
            raise ConfigError(f"Missing WebRTC VAD. Install it: {uv_sync_hint('audio-processing')}") from exc
        if rate not in (8000, 16000, 24000, 32000, 48000):
            raise ConfigError(f"Unsupported speech detector sample rate: {rate}")
        self.rate = rate
        self._vad_rate = 16000 if rate == 24000 else rate
        self._converter = _FixedRateConverter(rate, self._vad_rate) if rate == 24000 else None
        self.detector = webrtcvad.Vad(3)
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.voiced = False
        self.voice_ms = 0
        self.silence_ms = 0

    def feed(self, pcm: bytes) -> str | None:
        if len(pcm) != self.rate // 50 * 2:
            raise RuntimeError("Speech activity requires complete 20 ms PCM frames")
        frame = self._converter.convert(pcm) if self._converter is not None else pcm
        voiced = bool(self.detector.is_speech(frame, self._vad_rate))
        self.voiced = voiced
        if not self.active:
            self.voice_ms = self.voice_ms + 20 if voiced else 0
            if self.voice_ms >= self.onset_ms:
                self.active = True
                self.silence_ms = 0
                return "start"
        else:
            self.silence_ms = 0 if voiced else self.silence_ms + 20
            if self.silence_ms >= 900:
                self.reset()
                return "end"
        return None


class EchoStream:
    """AEC3 reference on a sample timeline, independent of RTSP arrival bursts.

    render() belongs to the output thread and capture() to the microphone thread.
    The native AEC instance is touched only by capture(). History and timing
    samples are bounded so a long live session does not accumulate memory.
    """

    def __init__(self, render_rate: int, gain: float = 1.0):
        try:
            import av
            import numpy as np
            from pywebrtc_audio import EchoCanceller
        except ImportError as exc:
            raise ConfigError(f"Missing AEC dependencies. Install them: {uv_sync_hint('audio-processing')}") from exc
        self.np, self.av = np, av
        self.capture_rate = 16000
        self.render_rate, self.gain = render_rate, gain
        self.aec = EchoCanceller(sample_rate=self.capture_rate)
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=self.capture_rate)
        self.lock = threading.Lock()
        self.reference: deque = deque()
        self.render_origin: float | None = None
        self.render_samples = self.reference_samples = self.capture_samples = 0
        self.capture_origin: float | None = None
        self.reference_shortfall_samples = 0
        self.capture_lag = self.max_capture_lag = 0.0

    def render(self, pcm: bytes, sent_at: float) -> None:
        if len(pcm) % 2:
            raise RuntimeError("Render PCM must contain complete int16 samples")
        np = self.np
        data = np.frombuffer(pcm, "<i2")
        if self.gain != 1.0:
            data = np.rint(np.clip(data.astype(np.float32) * self.gain, -32768, 32767)).astype(np.int16)
        frame = self.av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.render_rate
        frame.pts, frame.time_base = self.render_samples, Fraction(1, self.render_rate)
        self.render_samples += len(data)
        frames = self.resampler.resample(frame)
        with self.lock:
            if self.render_origin is None:
                self.render_origin = sent_at
            for converted in frames:
                samples = converted.to_ndarray().reshape(-1).copy()
                self.reference.append((self.reference_samples, samples))
                self.reference_samples += len(samples)
            keep_from = self.reference_samples - 10 * self.capture_rate
            while self.reference and self.reference[0][0] + len(self.reference[0][1]) < keep_from:
                self.reference.popleft()

    def _reference(self, at: float, count: int) -> Any:
        result = self.np.zeros(count, self.np.int16)
        with self.lock:
            if self.render_origin is None:
                return result
            start = round((at - self.render_origin) * self.capture_rate)
            end = start + count
            if end > self.reference_samples:
                self.reference_shortfall_samples += min(count, end - self.reference_samples)
            for pos, samples in reversed(self.reference):
                if pos >= end:
                    continue
                if pos + len(samples) <= start:
                    break
                left, right = max(pos, start), min(pos + len(samples), end)
                result[left - start : right - start] = samples[left - pos : right - pos]
        return result

    def capture(self, pcm: bytes, received_at: float) -> bytes:
        np = self.np
        samples = np.frombuffer(pcm, "<i2")
        if len(samples) != self.capture_rate // 50:
            raise RuntimeError("Microphone cleanup requires complete 20 ms frames at 16 kHz")
        origin = received_at - (self.capture_samples + len(samples)) / self.capture_rate
        self.capture_origin = origin if self.capture_origin is None else min(self.capture_origin, origin)
        self.capture_lag = origin - self.capture_origin
        self.max_capture_lag = max(self.max_capture_lag, self.capture_lag)
        at = self.capture_origin + self.capture_samples / self.capture_rate
        cleaned = self.aec.process(np.ascontiguousarray(samples), self._reference(at, len(samples)))
        self.capture_samples += len(samples)
        return cleaned.astype("<i2", copy=False).tobytes()


class NvidiaDenoiser:
    """The installed NVIDIA 16 kHz denoiser; never substitutes another effect."""

    def __init__(self):
        if sys.platform != "win32":
            raise ConfigError("aec-nvidia currently needs the Windows NVIDIA Audio Effects SDK")
        import numpy as np

        self.np = np
        sdk = Path(os.environ.get("NVIDIA_AFX_SDK", r"C:\Program Files\NVIDIA Corporation\NVIDIA Audio Effects SDK"))
        model = sdk / "models/denoiser_16k.trtpkg"
        if not (sdk / "NVAudioEffects.dll").is_file() or not model.is_file():
            raise ConfigError("Install the NVIDIA Audio Effects SDK with denoiser_16k, or set NVIDIA_AFX_SDK to its directory")
        self.directory = os.add_dll_directory(str(sdk))
        self.state = ct.c_void_p()
        try:
            self.api = ct.CDLL(str(sdk / "NVAudioEffects.dll"))
            fp = ct.POINTER(ct.c_float)
            signatures = {
                "CreateEffect": [ct.c_char_p, ct.POINTER(ct.c_void_p)],
                "SetString": [ct.c_void_p, ct.c_char_p, ct.c_char_p],
                "SetFloat": [ct.c_void_p, ct.c_char_p, ct.c_float],
                "GetU32": [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_uint)],
                "Load": [ct.c_void_p],
                "Run": [ct.c_void_p, ct.POINTER(fp), ct.POINTER(fp), ct.c_uint, ct.c_uint],
                "DestroyEffect": [ct.c_void_p],
            }
            for name, args in signatures.items():
                fn = getattr(self.api, "NvAFX_" + name)
                fn.argtypes, fn.restype = args, ct.c_int
            self._call("CreateEffect", b"denoiser", ct.byref(self.state))
            self._call("SetString", self.state, b"model_path", str(model).encode("utf-8"))
            self._call("SetFloat", self.state, b"intensity_ratio", 1.0)
            self._call("Load", self.state)
            for key, expected in (
                ("input_sample_rate", 16000),
                ("output_sample_rate", 16000),
                ("num_input_samples_per_frame", 160),
                ("num_output_samples_per_frame", 160),
                ("num_input_channels", 1),
                ("num_output_channels", 1),
            ):
                value = ct.c_uint()
                self._call("GetU32", self.state, key.encode(), ct.byref(value))
                if value.value != expected:
                    raise RuntimeError(f"Unsupported NVIDIA format: {key}={value.value}")
            self.input, self.output = np.empty(160, np.float32), np.empty(160, np.float32)
            self.inputs = (fp * 1)(self.input.ctypes.data_as(fp))
            self.outputs = (fp * 1)(self.output.ctypes.data_as(fp))
        except BaseException:
            self.close()
            raise

    def _call(self, name: str, *args: Any) -> None:
        status = getattr(self.api, "NvAFX_" + name)(*args)
        if status:
            raise RuntimeError(f"NvAFX_{name} failed with status {status}")

    def process(self, pcm: bytes) -> bytes:
        np = self.np
        samples = np.frombuffer(pcm, "<i2")
        if len(samples) != 320:
            raise RuntimeError("NVIDIA microphone cleanup requires 20 ms at 16 kHz")
        result = np.empty(320, np.float32)
        for offset in (0, 160):
            self.input[:] = samples[offset : offset + 160] / 32768.0
            self._call("Run", self.state, self.inputs, self.outputs, 160, 1)
            result[offset : offset + 160] = self.output
        if not np.isfinite(result).all():
            raise RuntimeError("NVIDIA returned nonfinite PCM")
        return np.rint(np.clip(result * 32768, -32768, 32767)).astype("<i2").tobytes()

    def close(self) -> None:
        try:
            if self.state.value:
                state, self.state = self.state, ct.c_void_p()
                self._call("DestroyEffect", state)
        finally:
            self.directory.close()


class MicrophoneProcessor:
    """One cleanup chain for a live body, kept across provider conversations."""

    def __init__(self, render_rate: int, gain: float, capture_rate: int = 16000):
        if capture_rate not in SUPPORTED_RATES:
            raise ConfigError(f"Microphone cleanup requires an 8, 16, or 24 kHz microphone; got {capture_rate} Hz")
        SpeechActivity(capture_rate)  # Check every selected dependency before opening the hardware.
        self.capture_rate = capture_rate
        self._to_16k = None if capture_rate == 16000 else _FixedRateConverter(capture_rate, 16000)
        self._from_16k = None if capture_rate == 16000 else _FixedRateConverter(16000, capture_rate)
        self.echo = EchoStream(render_rate, gain)
        self.noise = NvidiaDenoiser()
        self.timings: deque[float] = deque(maxlen=2000)
        self.calls = 0
        self.lock = threading.Lock()

    def render(self, pcm: bytes, sent_at: float) -> None:
        self.echo.render(pcm, sent_at)

    def capture(self, pcm: bytes, received_at: float) -> bytes:
        started = time.perf_counter()
        if self._to_16k is not None:
            pcm = self._to_16k.convert(pcm)
        cleaned = self.noise.process(self.echo.capture(pcm, received_at))
        if self._from_16k is not None:
            cleaned = self._from_16k.convert(cleaned)
        with self.lock:
            self.timings.append((time.perf_counter() - started) * 1000)
            self.calls += 1
        return cleaned

    def stats(self) -> dict[str, Any]:
        with self.lock:
            times = list(self.timings)
            calls = self.calls
        return {
            "mode": "aec-nvidia",
            "calls": calls,
            "recent_p50_ms": float(self.echo.np.median(times)) if times else None,
            "recent_p99_ms": float(self.echo.np.percentile(times, 99)) if times else None,
            "capture_lag_seconds": round(self.echo.capture_lag, 3),
            "max_capture_lag_seconds": round(self.echo.max_capture_lag, 3),
            "reference_shortfall_seconds": self.echo.reference_shortfall_samples / self.echo.capture_rate,
        }

    def close(self) -> None:
        self.noise.close()
