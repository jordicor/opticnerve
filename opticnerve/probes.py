"""On-site tuning: how slow each camera path is, and how loud and late the speaker echo is.

latency_probe  times a snapshot, the first frame and the first audio chunk of the long-lived
               decoders, a tiny pan there and back (each move ends with Stop) and the start
               of a clip on the speaker (go2rtc answers the POST when playback starts).
echo_probe     plays a logarithmic sweep through the realtime voice path (VoiceBus) while the
               camera microphone records, finds the sweep by cross-correlation and writes
               echo.json in the camera's folder (paths.camera_dir): the round trip from VoiceBus.write() to the echo
               arriving in the AudioStream, and the echo gain (mic RMS / speaker RMS).

Realtime sessions read echo.json to size the half-duplex tail (no mic audio reaches the
model while its own voice can still be heard) and the barge-in threshold. Both probes
move or sound the camera: run them on site, with the room quiet.
"""

from __future__ import annotations

import json
import math
import queue
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import paths
from .body import AudioStream, FrameStream, require_numpy
from .config import Config
from .errors import ConfigError
from .launcher import cli_name
from .media import snapshot
from .ptz import PtzSession
from .security import mask_secret
from .sounds import sound_path
from .speaker import send_audio_go2rtc

ECHO_FILE = "echo.json"
ECHO_VERSION = 1
PROBE_ERRORS = (RuntimeError, OSError, TimeoutError)
FIRST_DATA_TIMEOUT_SECONDS = 15.0
PTZ_PROBE_SECONDS = 0.2
PTZ_PROBE_SPEED = 0.3
SPEAKER_PROBE_SOUND = "tick"

ECHO_RATE = 16000
ECHO_OUTPUT_RATE = 24000
ECHO_CHUNK_MS = 20
SWEEP_SECONDS = 0.8
SWEEP_START_HZ = 300.0
SWEEP_END_HZ = 3400.0
SWEEP_AMPLITUDE = 0.5
ECHO_LEAD_IN_SECONDS = 1.0
ECHO_SEARCH_BEFORE_SECONDS = 0.1
MAX_ECHO_LATENCY_SECONDS = 2.5
# Sweeps are spaced so that each search window holds only its own echo.
ECHO_GAP_SECONDS = MAX_ECHO_LATENCY_SECONDS + 0.1
MIN_ECHO_CORRELATION = 0.3
MAX_REPEATS = 10
# A sweep must have played (plus the output tail) within its length and this margin.
ECHO_FLUSH_MARGIN_SECONDS = 1.0
ECHO_QUEUE_MARGIN_SECONDS = 2.0

Clock = Callable[[], float]


# ---------------------------------------------------------------------------
# echo.json


@dataclass(frozen=True)
class EchoCalibration:
    latency_seconds: float
    echo_gain: float
    noise_rms: float
    correlation: float
    measured_at: str
    source: str


def echo_file(camera: str) -> Path:
    """The echo of a camera (its speaker into its own microphone, in its room)."""
    path = paths.camera_dir(camera)
    path.mkdir(parents=True, exist_ok=True)
    return path / ECHO_FILE


def save_echo_calibration(camera: str, calibration: EchoCalibration) -> Path:
    path = echo_file(camera)
    path.write_text(json.dumps({"version": ECHO_VERSION, **asdict(calibration)}, indent=2), encoding="utf-8")
    return path


def load_echo_calibration(camera: str) -> Optional[EchoCalibration]:
    """The last probe-echo result of ``camera``, or None when its echo was never measured."""
    path = echo_file(camera)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}. Run '{cli_name()} probe-echo' again") from exc
    if not isinstance(raw, dict) or raw.get("version") != ECHO_VERSION:
        raise ConfigError(f"Unsupported echo calibration {path}. Run '{cli_name()} probe-echo' again")
    try:
        calibration = EchoCalibration(
            latency_seconds=float(raw["latency_seconds"]),
            echo_gain=float(raw["echo_gain"]),
            noise_rms=float(raw["noise_rms"]),
            correlation=float(raw["correlation"]),
            measured_at=str(raw["measured_at"]),
            source=str(raw["source"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Incomplete echo calibration {path} ({exc}). Run '{cli_name()} probe-echo' again") from exc
    if not (0.0 <= calibration.latency_seconds <= MAX_ECHO_LATENCY_SECONDS and calibration.echo_gain >= 0.0):
        raise ConfigError(f"Implausible echo calibration in {path}. Run '{cli_name()} probe-echo' again")
    return calibration


# ---------------------------------------------------------------------------
# Echo analysis (pure: synthetic signals in the tests, the camera on site)


def _pcm_to_float(np: Any, pcm: bytes) -> Any:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0


def _rms(np: Any, signal: Any) -> float:
    return float(math.sqrt(float(np.mean(signal * signal)))) if len(signal) else 0.0


def mic_timeline(chunks: Sequence[Tuple[float, bytes]], rate: int) -> Tuple[float, bytes]:
    """(monotonic time of sample 0, concatenated PCM) from AudioStream chunks.

    Each chunk's timestamp is when its last sample was read; the median offset over all
    chunks cancels the jitter of individual reads.
    """
    if not chunks:
        raise RuntimeError("The microphone delivered no audio during the echo probe")
    offsets: List[float] = []
    total = 0
    for timestamp, data in chunks:
        total += len(data) // 2
        offsets.append(timestamp - total / rate)
    return statistics.median(offsets), b"".join(data for _, data in chunks)


def find_echo(np: Any, mic: Any, reference: Any, start: int, stop: int) -> Tuple[int, float]:
    """(sample index in mic where reference starts, normalized correlation) within [start, stop)."""
    start = max(0, start)
    stop = min(len(mic), stop + len(reference))
    window = mic[start:stop]
    if len(window) < len(reference):
        raise RuntimeError("The microphone recording ended before the sweep could be heard")
    size = 1 << int(math.ceil(math.log2(len(window) + len(reference))))
    correlation = np.fft.irfft(np.fft.rfft(window, size) * np.conj(np.fft.rfft(reference, size)), size)
    lags = len(window) - len(reference) + 1
    scores = correlation[:lags]
    peak = int(np.argmax(np.abs(scores)))
    segment = window[peak : peak + len(reference)]
    denominator = float(np.linalg.norm(reference) * np.linalg.norm(segment))
    normalized = abs(float(scores[peak])) / denominator if denominator > 0 else 0.0
    return start + peak, normalized


def analyze_echo(
    reference_pcm: bytes,
    mic_chunks: Sequence[Tuple[float, bytes]],
    played_at: Sequence[float],
    rate: int = ECHO_RATE,
) -> Dict[str, Any]:
    """Latency, gain and quality of each played sweep found in the microphone chunks."""
    np = require_numpy()
    if not played_at:
        raise ConfigError("analyze_echo needs at least one played sweep")
    reference = _pcm_to_float(np, reference_pcm)
    reference_rms = _rms(np, reference)
    if reference_rms <= 0:
        raise ConfigError("The reference sweep is silent")
    t0, pcm = mic_timeline(mic_chunks, rate)
    mic = _pcm_to_float(np, pcm)
    lead_end = int((played_at[0] - t0) * rate)
    noise_rms = _rms(np, mic[: max(0, lead_end)])
    sweeps: List[Dict[str, Any]] = []
    for played in played_at:
        expected = int((played - t0) * rate)
        start = expected - int(ECHO_SEARCH_BEFORE_SECONDS * rate)
        stop = expected + int(MAX_ECHO_LATENCY_SECONDS * rate)
        index, correlation = find_echo(np, mic, reference, start, stop)
        echo = mic[index : index + len(reference)]
        sweeps.append(
            {
                "latency_seconds": round(t0 + index / rate - played, 4),
                "echo_gain": round(_rms(np, echo) / reference_rms, 4),
                "correlation": round(correlation, 4),
            }
        )
    return {
        "latency_seconds": round(statistics.median(sweep["latency_seconds"] for sweep in sweeps), 4),
        "echo_gain": round(statistics.median(sweep["echo_gain"] for sweep in sweeps), 4),
        "correlation": round(min(sweep["correlation"] for sweep in sweeps), 4),
        "noise_rms": round(noise_rms, 5),
        "sweeps": sweeps,
    }


def _drain(subscriber: "queue.Queue[Any]") -> List[Tuple[float, bytes]]:
    chunks: List[Tuple[float, bytes]] = []
    while True:
        try:
            item = subscriber.get_nowait()
        except queue.Empty:
            return chunks
        if item is None:
            raise RuntimeError("The camera microphone stream ended during the echo probe")
        chunks.append((item[0], item[1]))


def echo_flush_timeout(tail_seconds: float) -> float:
    return SWEEP_SECONDS + tail_seconds + ECHO_FLUSH_MARGIN_SECONDS


def echo_capture_chunks(repeats: int, tail_seconds: float) -> int:
    """Microphone chunks the probe can record at most: the lead-in, then per sweep its longest flush and the gap."""
    seconds = ECHO_LEAD_IN_SECONDS + repeats * (echo_flush_timeout(tail_seconds) + ECHO_GAP_SECONDS)
    return math.ceil((seconds + ECHO_QUEUE_MARGIN_SECONDS) * 1000 / ECHO_CHUNK_MS)


def echo_probe(
    config: Config,
    *,
    repeats: int = 3,
    mic_factory: Optional[Callable[[], Any]] = None,
    out_factory: Optional[Callable[[int], Any]] = None,
    sleep: Callable[[float], Any] = time.sleep,
) -> Dict[str, Any]:
    """Play sweeps through the realtime voice path, find their echo in the camera mic, save echo.json.

    The microphone is subscribed only once the voice plays on the camera and drained before
    the voice closes, so the recording follows a known schedule and the queue is sized for it;
    a queue that filled up anyway lost audio, and the probe fails instead of guessing.
    """
    from .realtime.audio import VoiceBus, sweep_pcm

    if not 1 <= repeats <= MAX_REPEATS:
        raise ConfigError(f"--repeats must be within 1..{MAX_REPEATS}; got {repeats}")
    reference = sweep_pcm(ECHO_RATE, SWEEP_SECONDS, SWEEP_START_HZ, SWEEP_END_HZ, SWEEP_AMPLITUDE)
    output_sweep = sweep_pcm(ECHO_OUTPUT_RATE, SWEEP_SECONDS, SWEEP_START_HZ, SWEEP_END_HZ, SWEEP_AMPLITUDE)
    mic = (mic_factory or (lambda: AudioStream(config, None, ECHO_RATE, ECHO_CHUNK_MS)))()
    try:
        out = (out_factory or (lambda rate: VoiceBus(config, None, rate)))(ECHO_OUTPUT_RATE)
        played_at: List[float] = []
        try:
            out.start_playback()
            flush_timeout = echo_flush_timeout(out.tail_seconds)
            capacity = echo_capture_chunks(repeats, out.tail_seconds)
            subscriber = mic.subscribe(maxsize=capacity)
            # RTSP probing can take longer than the lead-in. Do not play an unrecorded sweep.
            try:
                first = subscriber.get(timeout=FIRST_DATA_TIMEOUT_SECONDS)
            except queue.Empty as exc:
                raise TimeoutError(f"No microphone audio within {FIRST_DATA_TIMEOUT_SECONDS:g}s before the echo probe") from exc
            if first is None:
                raise RuntimeError("The camera microphone stream ended before the echo probe")
            sleep(ECHO_LEAD_IN_SECONDS)
            for _ in range(repeats):
                played_at.append(out.write(output_sweep))
                if not out.flush(timeout=flush_timeout):
                    raise RuntimeError(f"The camera voice did not play the {SWEEP_SECONDS:g}s sweep within {flush_timeout:g}s")
                sleep(ECHO_GAP_SECONDS)
            # Another sound on the camera would have replaced the sweeps: name that, not a quiet room.
            out.check_playback()
            chunks = [(first[0], first[1]), *_drain(subscriber)]
        finally:
            out.close()
        source = mic.stats().get("source", "")
    finally:
        mic.close()
    if len(chunks) >= capacity:
        raise RuntimeError(
            f"The echo probe lost microphone audio: its queue of {capacity} chunks "
            f"({capacity * ECHO_CHUNK_MS / 1000:g}s) filled up, so the recording has a gap"
        )
    result = analyze_echo(reference, chunks, played_at)
    if result["correlation"] < MIN_ECHO_CORRELATION:
        raise RuntimeError(
            f"The sweep was not found clearly in the camera microphone (correlation {result['correlation']:.2f} < "
            f"{MIN_ECHO_CORRELATION}). Check that the speaker plays ('{cli_name()} sound hello') and that the room is quiet"
        )
    calibration = EchoCalibration(
        latency_seconds=result["latency_seconds"],
        echo_gain=result["echo_gain"],
        noise_rms=result["noise_rms"],
        correlation=result["correlation"],
        measured_at=datetime.now().isoformat(timespec="seconds"),
        source=mask_secret(str(source)),
    )
    return {**result, "saved": str(save_echo_calibration(config.camera_profile, calibration))}


# ---------------------------------------------------------------------------
# Latency


def _timed(clock: Clock, action: Callable[[], Any]) -> float:
    started = clock()
    action()
    return round(clock() - started, 4)


def _step(results: Dict[str, Any], name: str, measure: Callable[[], Dict[str, Any]]) -> None:
    try:
        results[name] = measure()
    except ConfigError:
        raise  # a configuration mistake fails the whole probe, it is not a measurement
    except PROBE_ERRORS as exc:
        results[name] = {"error": mask_secret(str(exc)) or type(exc).__name__}


def latency_probe(
    config: Config,
    *,
    repeats: int = 3,
    clock: Clock = time.monotonic,
    snapshot_fn: Callable[..., Any] = snapshot,
    frame_stream_factory: Callable[..., Any] = FrameStream,
    audio_stream_factory: Callable[..., Any] = AudioStream,
    ptz_factory: Callable[[Config], Any] = PtzSession,
    play_fn: Callable[..., Any] = send_audio_go2rtc,
) -> Dict[str, Any]:
    """Time every camera path once (snapshots ``repeats`` times); failures are reported per step."""
    if not 1 <= repeats <= MAX_REPEATS:
        raise ConfigError(f"--repeats must be within 1..{MAX_REPEATS}; got {repeats}")
    results: Dict[str, Any] = {}

    def measure_snapshot() -> Dict[str, Any]:
        times: List[float] = []
        for _ in range(repeats):
            path = paths.runtime_dir() / f"probe-snapshot-{uuid.uuid4().hex}.jpg"
            try:
                times.append(_timed(clock, lambda: snapshot_fn(config, str(path), config.sensor_stream)))
            finally:
                path.unlink(missing_ok=True)
        return {"stream": config.sensor_stream, "median_seconds": statistics.median(times), "seconds": times}

    def measure_first_frame() -> Dict[str, Any]:
        started = clock()
        stream = frame_stream_factory(config, None)
        try:
            stream.latest(timeout=FIRST_DATA_TIMEOUT_SECONDS)
            return {"source": stream.stats().get("source"), "seconds": round(clock() - started, 4)}
        finally:
            stream.close()

    def measure_first_audio() -> Dict[str, Any]:
        started = clock()
        stream = audio_stream_factory(config, None)
        try:
            subscriber = stream.subscribe()
            try:
                item = subscriber.get(timeout=FIRST_DATA_TIMEOUT_SECONDS)
            except queue.Empty as exc:
                raise TimeoutError(f"No audio within {FIRST_DATA_TIMEOUT_SECONDS:g}s") from exc
            if item is None:
                stream.level()
                raise RuntimeError("The audio stream ended before the first chunk")
            return {"source": stream.stats().get("source"), "seconds": round(clock() - started, 4)}
        finally:
            stream.close()

    def measure_ptz() -> Dict[str, Any]:
        session = ptz_factory(config)
        connect_and_stop = _timed(clock, session.stop)
        there = _timed(clock, lambda: session.move_velocity(PTZ_PROBE_SPEED, 0.0, PTZ_PROBE_SECONDS))
        back = _timed(clock, lambda: session.move_velocity(-PTZ_PROBE_SPEED, 0.0, PTZ_PROBE_SECONDS))
        stop = _timed(clock, session.stop)
        return {
            "connect_and_stop_seconds": connect_and_stop,
            "move_seconds": PTZ_PROBE_SECONDS,
            "move_overhead_seconds": round(statistics.median([there, back]) - PTZ_PROBE_SECONDS, 4),
            "stop_seconds": stop,
        }

    def measure_speaker() -> Dict[str, Any]:
        clip = sound_path(config, SPEAKER_PROBE_SOUND)
        return {"sound": SPEAKER_PROBE_SOUND, "post_seconds": _timed(clock, lambda: play_fn(config, str(clip), None))}

    _step(results, "snapshot", measure_snapshot)
    _step(results, "first_frame", measure_first_frame)
    _step(results, "first_audio", measure_first_audio)
    _step(results, "ptz", measure_ptz)
    _step(results, "speaker_start", measure_speaker)
    results["failed"] = [name for name, value in results.items() if isinstance(value, dict) and "error" in value]
    return results


def format_latency(results: Dict[str, Any]) -> str:
    lines = []
    labels = {
        "snapshot": ("snapshot", "median_seconds"),
        "first_frame": ("first video frame", "seconds"),
        "first_audio": ("first audio chunk", "seconds"),
        "speaker_start": ("speaker clip start (POST)", "post_seconds"),
    }
    for key, (label, field) in labels.items():
        value = results.get(key, {})
        lines.append(f"{label:28s} {value['error'] if 'error' in value else f'{value[field]:.3f} s'}")
    ptz = results.get("ptz", {})
    if "error" in ptz:
        lines.append(f"{'pan/tilt':28s} {ptz['error']}")
    else:
        lines.append(f"{'pan/tilt connect + stop':28s} {ptz['connect_and_stop_seconds']:.3f} s")
        lines.append(f"{'pan/tilt move overhead':28s} {ptz['move_overhead_seconds']:.3f} s")
        lines.append(f"{'pan/tilt stop':28s} {ptz['stop_seconds']:.3f} s")
    return "\n".join(lines)


def format_echo(result: Dict[str, Any]) -> str:
    return "\n".join(
        [
            f"round trip (voice out -> mic)  {result['latency_seconds']:.3f} s",
            f"echo gain (mic / speaker RMS)  {result['echo_gain']:.3f}",
            f"room noise RMS                 {result['noise_rms']:.4f}",
            f"weakest sweep correlation      {result['correlation']:.2f}",
            f"saved                          {result['saved']}",
        ]
    )
