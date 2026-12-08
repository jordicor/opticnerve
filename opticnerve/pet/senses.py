"""Cheap, debounced senses: what the camera sees and hears, turned into a few events.

VisionSense reads ~5 fps frames of the sensor stream and computes per-frame features
with numpy/OpenCV on a FEATURE_WIDTH copy: brightness, saturation (IR night mode is
gray), edge density and Laplacian variance (a covered lens has no edges, whether it reads
black by day or IR-saturated white by night), motion energy and side. Faces (YuNet, see
faces.py) are checked on the full frame every face_interval and published to a FaceWatch
with the head position, for searches and conversations.
AudioSense follows the RMS of each audio chunk against an adaptive noise floor.

Both senses ignore the pet's own body: input is dropped while the head moves, for a
short settle time after it stopped, and while the speaker plays (self-hearing). A
dropped frame resets the motion baseline and every not-yet-confirmed debounce, so a
change must be seen for its full debounce time on input that can be trusted.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .faces import Face, FaceWatch, Sighting
from .pictures import STILL_SHIFT_PIXELS, frame_shift

EVENT_KINDS = (
    "lens_blocked",
    "lens_clear",
    "motion_start",
    "motion_stop",
    "motion_edge",
    "person_arrived",
    "room_empty",
    "face_close",
    "dark",
    "light",
    "light_flash",
    "loud_noise",
    "voice_activity",
    "wake_request",
)
STALL_SECONDS = 30.0
POLL_SECONDS = 0.5
ACTIVITY_GAP_SECONDS = 1.0
# A face counts as someone around (presence, face_close) only while something moved recently:
# a face in a poster or a photo on the shelf never moves.
FACE_MOTION_WINDOW_SECONDS = 10.0
# Features (brightness, edges, motion) are computed on a copy this wide: their thresholds were tuned there.
FEATURE_WIDTH = 320

FaceDetector = Callable[[Any], Sequence[Face]]
HeadPosition = Callable[[], Optional[Tuple[float, float]]]


@dataclass(frozen=True)
class Event:
    kind: str
    ts: float
    data: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "data": dict(self.data)}


Emit = Callable[[Event], None]


def require_vision() -> Tuple[Any, Any]:
    from ..body import require_numpy
    from ..vision import require_cv2

    return require_cv2(), require_numpy()


class Debounce:
    """A boolean that flips only after the opposite value was seen for long enough."""

    def __init__(self, on_seconds: float, off_seconds: float, state: bool = False):
        self.on_seconds = on_seconds
        self.off_seconds = off_seconds
        self.state = state
        self._since: Optional[float] = None

    @property
    def pending(self) -> bool:
        return self._since is not None

    def update(self, active: bool, now: float) -> Optional[bool]:
        """The new state when it just flipped, else None."""
        if active == self.state:
            self._since = None
            return None
        if self._since is None:
            self._since = now
        if now - self._since >= (self.on_seconds if active else self.off_seconds):
            self.state = active
            self._since = None
            return active
        return None

    def reset_pending(self) -> None:
        self._since = None


class SelfGate:
    """Why the senses must not trust their input right now: the body is moving, settling or speaking."""

    def __init__(self, body: Any, settle_seconds: float = 0.6, *, include_speaking: bool = True):
        self._body = body
        self._settle_seconds = settle_seconds
        self._include_speaking = include_speaking

    def reason(self) -> Optional[str]:
        if self._body.moving():
            return "moving"
        if self._body.seconds_since_motion() < self._settle_seconds:
            return "settling"
        if self._include_speaking and self._body.speaking():
            return "speaking"
        return None


# ---------------------------------------------------------------------------
# Vision


@dataclass(frozen=True)
class VisionSettings:
    blocked_seconds: float = 1.5
    clear_seconds: float = 0.6
    dark_seconds: float = 10.0
    light_seconds: float = 5.0
    blocked_edges: float = 0.004
    blocked_laplacian: float = 25.0
    dark_saturation: float = 0.04
    dark_brightness: float = 0.08
    pixel_threshold: int = 25
    motion_fraction: float = 0.01
    global_change: float = 0.6
    motion_start_seconds: float = 0.4
    motion_stop_seconds: float = 2.0
    edge_band: float = 0.25
    edge_min_fraction: float = 0.002
    edge_max_fraction: float = 0.06
    edge_hits: int = 2
    edge_refractory: float = 4.0
    arrive_still_seconds: float = 300.0
    empty_seconds: float = 180.0
    face_interval: float = 0.4
    face_close_width: float = 0.25
    face_close_hits: int = 2
    flash_jump: float = 0.2
    flash_refractory: float = 3.0
    brightness_ema: float = 0.3


@dataclass(frozen=True)
class FrameFeatures:
    brightness: float
    saturation: Optional[float]
    edge_density: float
    laplacian_var: float
    motion: Optional[float]
    motion_x: Optional[Tuple[float, float, float]]
    blocked: bool
    dark: bool

    @property
    def motion_side(self) -> Optional[str]:
        if self.motion_x is None:
            return None
        center = self.motion_x[1]
        return "left" if center < 1.0 / 3.0 else "right" if center > 2.0 / 3.0 else "center"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "brightness": round(self.brightness, 3),
            "saturation": None if self.saturation is None else round(self.saturation, 3),
            "edge_density": round(self.edge_density, 4),
            "laplacian_var": round(self.laplacian_var, 1),
            "motion": None if self.motion is None else round(self.motion, 4),
            "motion_side": self.motion_side,
            "blocked": self.blocked,
            "dark": self.dark,
        }


def frame_features(frame: Any, previous_blur: Any, settings: VisionSettings, cv2: Any, np: Any) -> Tuple[FrameFeatures, Any, Any]:
    """(features, gray, blurred gray) of one BGR or gray frame; motion compares against ``previous_blur``."""
    if frame.ndim == 2:
        gray = frame
        saturation: Optional[float] = None
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        saturation = float(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) / 255.0
    brightness = float(gray.mean()) / 255.0
    edge_density = float(np.count_nonzero(cv2.Canny(gray, 50, 150))) / gray.size
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    blocked = edge_density < settings.blocked_edges and laplacian_var < settings.blocked_laplacian
    is_ir = saturation is not None and saturation < settings.dark_saturation
    dark = not blocked and (is_ir or brightness < settings.dark_brightness)
    motion: Optional[float] = None
    motion_x: Optional[Tuple[float, float, float]] = None
    if previous_blur is not None and previous_blur.shape == blurred.shape:
        mask = cv2.absdiff(blurred, previous_blur) > settings.pixel_threshold
        motion = float(np.count_nonzero(mask)) / mask.size
        if motion > 0.0:
            xs = np.nonzero(mask)[1].astype(np.float64) / max(1, mask.shape[1] - 1)
            low, center, high = np.percentile(xs, [10, 50, 90])
            motion_x = (float(low), float(center), float(high))
    features = FrameFeatures(
        brightness=brightness,
        saturation=saturation,
        edge_density=edge_density,
        laplacian_var=laplacian_var,
        motion=motion,
        motion_x=motion_x,
        blocked=blocked,
        dark=dark,
    )
    return features, gray, blurred


class VisionSense:
    """Frame features -> debounced events: lens, darkness, flashes, motion, presence and close faces."""

    def __init__(
        self,
        settings: VisionSettings = VisionSettings(),
        *,
        face_detector: Optional[FaceDetector] = None,
        watch: Optional[FaceWatch] = None,
        head: Optional[HeadPosition] = None,
    ):
        """Without ``face_detector`` there are no faces at all; ``watch`` gets every face check,
        with the head position from ``head`` (None when it is unknown or the head moves)."""
        self.settings = settings
        self._cv2, self._np = require_vision()
        self._face_detector = face_detector
        self._watch = watch
        self._head = head
        self._lens = Debounce(settings.blocked_seconds, settings.clear_seconds)
        self._dark = Debounce(settings.dark_seconds, settings.light_seconds)
        self._motion = Debounce(settings.motion_start_seconds, settings.motion_stop_seconds)
        self._previous: Any = None
        # The full previous frame, to tell whether the picture itself still moves (see _head_if_still).
        self._previous_frame: Any = None
        self._brightness_ema: Optional[float] = None
        self._last_flash = -math.inf
        self._edge_side: Optional[str] = None
        self._edge_count = 0
        self._last_edge = -math.inf
        self._last_face_check = -math.inf
        self._last_any_motion = -math.inf
        self._face_hits = 0
        self._face_misses = 0
        self._face_armed = True
        self._started_at: Optional[float] = None
        self._last_activity: Optional[float] = None
        self._stillness_before_burst = math.inf
        self._present: Optional[bool] = None
        self.last_features: Optional[FrameFeatures] = None

    @property
    def lens_blocked(self) -> bool:
        return self._lens.state

    @property
    def present(self) -> Optional[bool]:
        return self._present

    def process(self, ts: float, frame: Any, gate_reason: Optional[str] = None) -> List[Event]:
        if self._started_at is None:
            self._started_at = ts
        if gate_reason is not None:
            self.reset_baseline()
            return []
        settings = self.settings
        previous_frame, self._previous_frame = self._previous_frame, frame
        small = frame
        if frame.shape[1] > FEATURE_WIDTH:
            height = max(1, round(frame.shape[0] * FEATURE_WIDTH / frame.shape[1]))
            small = self._cv2.resize(frame, (FEATURE_WIDTH, height), interpolation=self._cv2.INTER_AREA)
        features, _, blurred = frame_features(small, self._previous, settings, self._cv2, self._np)
        self._previous = blurred
        self.last_features = features
        events: List[Event] = []

        lens_change = self._lens.update(features.blocked, ts)
        if lens_change is not None:
            kind = "lens_blocked" if lens_change else "lens_clear"
            events.append(Event(kind, ts, {"brightness": round(features.brightness, 3)}))
        lens_unsure = features.blocked or self._lens.state

        if not lens_unsure:
            if self._brightness_ema is not None:
                jump = features.brightness - self._brightness_ema
                if jump > settings.flash_jump and ts - self._last_flash >= settings.flash_refractory:
                    self._last_flash = ts
                    events.append(Event("light_flash", ts, {"jump": round(jump, 3)}))
            ema = self._brightness_ema
            self._brightness_ema = (
                features.brightness if ema is None else ema + settings.brightness_ema * (features.brightness - ema)
            )
            dark_change = self._dark.update(features.dark, ts)
            if dark_change is not None:
                events.append(Event("dark" if dark_change else "light", ts, {"brightness": round(features.brightness, 3)}))

        motion_frame = False
        motion_change: Optional[bool] = None
        if not lens_unsure and features.motion is not None:
            if features.motion >= settings.edge_min_fraction:
                self._last_any_motion = ts
            if features.motion > settings.global_change:
                # The whole image changed (lights, IR switch): not something moving in the room.
                self._motion.reset_pending()
            else:
                motion_frame = features.motion >= settings.motion_fraction
                motion_change = self._motion.update(motion_frame, ts)
                if motion_change is True:
                    events.append(Event("motion_start", ts, {"side": features.motion_side, "energy": round(features.motion, 4)}))
                elif motion_change is False:
                    events.append(Event("motion_stop", ts))
                events.extend(self._edge_motion(ts, features))

        face_seen = False
        if self._face_detector is not None and ts - self._last_face_check >= settings.face_interval:
            self._last_face_check = ts
            # A covered lens or a view with nothing in it (a blank wall a search turned to) shows nobody: the watch
            # still hears that, or a search waiting there would think the vision sense stopped.
            faces = [] if lens_unsure else list(self._face_detector(frame))
            if self._watch is not None:
                self._watch.publish(Sighting(ts, tuple(faces), self._head_if_still(frame, previous_frame)))
            if not lens_unsure and ts - self._last_any_motion <= FACE_MOTION_WINDOW_SECONDS:
                face_seen, face_events = self._faces(ts, faces)
                events.extend(face_events)

        events.extend(self._presence(ts, motion_frame or face_seen or features.blocked, motion_change is True or face_seen))
        return events

    def _head_if_still(self, frame: Any, previous_frame: Any) -> Optional[Tuple[float, float]]:
        """Where the head points in this frame, or None when that is unknown: the camera reports where the head
        was sent, not where it is, and a long turn still moves in frames after the move "ended". A face in a
        moving picture, placed with the target position, sent the gaze further the wrong way (2026-11-23)."""
        if self._head is None or previous_frame is None:
            return None
        head = self._head()
        if head is None or frame_shift(previous_frame, frame) > STILL_SHIFT_PIXELS:
            return None
        return head

    def reset_baseline(self) -> None:
        """Forget the previous frame and every unconfirmed change (after the head moved or the stream reopened)."""
        self._previous = None
        self._previous_frame = None
        self._brightness_ema = None
        for debounce in (self._lens, self._dark, self._motion):
            debounce.reset_pending()
        self._edge_side = None
        self._edge_count = 0
        self._face_hits = 0

    def _edge_motion(self, ts: float, features: FrameFeatures) -> List[Event]:
        settings = self.settings
        side: Optional[str] = None
        motion = features.motion or 0.0
        if features.motion_x is not None and settings.edge_min_fraction <= motion <= settings.edge_max_fraction:
            low, _, high = features.motion_x
            if high < settings.edge_band:
                side = "left"
            elif low > 1.0 - settings.edge_band:
                side = "right"
        if side is None:
            self._edge_side = None
            self._edge_count = 0
            return []
        self._edge_count = self._edge_count + 1 if side == self._edge_side else 1
        self._edge_side = side
        if self._edge_count >= settings.edge_hits and ts - self._last_edge >= settings.edge_refractory:
            self._last_edge = ts
            self._edge_count = 0
            return [Event("motion_edge", ts, {"side": side, "energy": round(motion, 4)})]
        return []

    def _faces(self, ts: float, faces: Sequence[Face]) -> Tuple[bool, List[Event]]:
        settings = self.settings
        if not faces:
            self._face_misses += 1
            self._face_hits = 0
            if self._face_misses >= settings.face_close_hits:
                self._face_armed = True
            return False, []
        biggest = max(faces, key=lambda face: face.width * face.height)
        relative, side = biggest.width, biggest.side
        if relative < settings.face_close_width:
            self._face_misses += 1
            self._face_hits = 0
            if self._face_misses >= settings.face_close_hits:
                self._face_armed = True
            return True, []
        self._face_misses = 0
        self._face_hits += 1
        if self._face_armed and self._face_hits >= settings.face_close_hits:
            self._face_armed = False
            return True, [Event("face_close", ts, {"width": round(relative, 3), "side": side})]
        return True, []

    def _presence(self, ts: float, activity: bool, arrival: bool) -> List[Event]:
        settings = self.settings
        events: List[Event] = []
        if activity:
            if self._last_activity is None or ts - self._last_activity > ACTIVITY_GAP_SECONDS:
                self._stillness_before_burst = math.inf if self._last_activity is None else ts - self._last_activity
            self._last_activity = ts
        if arrival and self._present is not True:
            if self._present is None or self._stillness_before_burst >= settings.arrive_still_seconds:
                still = self._stillness_before_burst
                events.append(Event("person_arrived", ts, {"still_seconds": None if math.isinf(still) else round(still, 1)}))
            self._present = True
        if self._present is not False and not self._lens.state:
            reference = self._last_activity if self._last_activity is not None else self._started_at
            if ts - reference >= settings.empty_seconds:
                if self._present:
                    events.append(Event("room_empty", ts, {"still_seconds": round(ts - reference, 1)}))
                self._present = False
        return events


def run_vision(sense: VisionSense, frames: Any, gate: SelfGate, emit: Emit, stop: threading.Event) -> str:
    """Feed a FrameStream to the sense until ``stop`` is set ("stopped") or a file source ends ("ended")."""
    counter = 0
    last_frame_at = time.monotonic()
    while not stop.is_set():
        try:
            counter, ts, frame = frames.wait_for_new(counter, timeout=POLL_SECONDS)
        except TimeoutError:
            if time.monotonic() - last_frame_at > STALL_SECONDS:
                raise RuntimeError(f"No video frame for {STALL_SECONDS:g}s; the pet cannot see")
            continue
        except EOFError:
            return "ended"
        last_frame_at = time.monotonic()
        for event in sense.process(ts, frame, gate.reason()):
            emit(event)
    return "stopped"


# ---------------------------------------------------------------------------
# Hearing


@dataclass(frozen=True)
class AudioSettings:
    loud_abs: float = 0.2
    loud_factor: float = 8.0
    loud_chunks: int = 2
    loud_refractory: float = 2.0
    voice_abs: float = 0.008
    voice_factor: float = 3.0
    voice_seconds: float = 0.3
    voice_gap_seconds: float = 0.12
    voice_end_seconds: float = 1.0
    floor_rise_seconds: float = 8.0
    floor_fall_seconds: float = 0.5
    min_floor: float = 0.0005
    echo_tail_seconds: float = 0.3
    max_chunk_seconds: float = 0.5


class AudioSense:
    """Chunk RMS -> loud_noise (a spike well above the noise floor) and voice_activity (sustained energy).
    ``levels`` (pet/hearing.SoundLevels) gets every chunk heard, the pet's own voice left out."""

    def __init__(self, settings: AudioSettings = AudioSettings(), levels: Any = None, *, noise_floor: Optional[float] = None):
        self.settings = settings
        self.levels = levels
        self.floor = noise_floor
        self._last_ts: Optional[float] = None
        self._gated_at = -math.inf
        self._loud_count = 0
        self._last_loud = -math.inf
        self._voice_start: Optional[float] = None
        self._last_voiced = -math.inf
        self._voice_reported = False

    def reset_baseline(self) -> None:
        """Forget the noise floor and every unconfirmed sound (the stream was closed and will reopen)."""
        self.floor = None
        self._last_ts = None
        self._loud_count = 0
        self.reset_voice()

    def reset_voice(self) -> None:
        """Start a new utterance while keeping the room's noise floor."""
        self._voice_start = None
        self._last_voiced = -math.inf
        self._voice_reported = False

    def process(self, ts: float, rms: float, gate_reason: Optional[str] = None) -> List[Event]:
        settings = self.settings
        previous_ts, self._last_ts = self._last_ts, ts
        if gate_reason is not None:
            self._gated_at = ts
        if ts - self._gated_at < settings.echo_tail_seconds:
            self._loud_count = 0
            self.reset_voice()
            return []
        if self.floor is None:
            self.floor = max(rms, settings.min_floor)
            return []
        floor = self.floor
        if self.levels is not None:
            self.levels.add(ts, rms, floor)
        events: List[Event] = []
        loud_threshold = max(settings.loud_abs, settings.loud_factor * floor)
        if rms > loud_threshold:
            self._loud_count += 1
            if self._loud_count == settings.loud_chunks and ts - self._last_loud >= settings.loud_refractory:
                self._last_loud = ts
                events.append(Event("loud_noise", ts, {"rms": round(rms, 4), "floor": round(floor, 5)}))
        else:
            self._loud_count = 0

        voiced = rms > max(settings.voice_abs, settings.voice_factor * floor)
        if voiced:
            if self._voice_start is None:
                self._voice_start = ts
            self._last_voiced = ts
            if not self._voice_reported and ts - self._voice_start >= settings.voice_seconds:
                self._voice_reported = True
                events.append(Event("voice_activity", ts, {"rms": round(rms, 4), "floor": round(floor, 5)}))
        elif self._voice_start is not None:
            silent_for = ts - self._last_voiced
            if silent_for > (settings.voice_end_seconds if self._voice_reported else settings.voice_gap_seconds):
                self._voice_start = None
                self._voice_reported = False

        dt = settings.max_chunk_seconds if previous_ts is None else max(0.0, min(settings.max_chunk_seconds, ts - previous_ts))
        tau = settings.floor_fall_seconds if rms < floor else settings.floor_rise_seconds
        self.floor = max(settings.min_floor, floor + (rms - floor) * (1.0 - math.exp(-dt / tau)))
        return events


def run_audio(sense: AudioSense, audio: Any, gate: SelfGate, emit: Emit, stop: threading.Event) -> str:
    """Feed an AudioStream's chunks to the sense until ``stop`` is set or a file source ends."""
    subscriber = audio.subscribe(maxsize=400)
    last_chunk_at = time.monotonic()
    while not stop.is_set():
        try:
            item = subscriber.get(timeout=POLL_SECONDS)
        except queue.Empty:
            if time.monotonic() - last_chunk_at > STALL_SECONDS:
                audio.unsubscribe(subscriber)
                raise RuntimeError(f"No audio for {STALL_SECONDS:g}s; the pet cannot hear")
            continue
        if item is None:
            if not audio.ended:
                audio.level()  # raises the stream's failure
            return "ended"
        last_chunk_at = time.monotonic()
        ts, _, rms = item
        for event in sense.process(ts, rms, gate.reason()):
            emit(event)
    audio.unsubscribe(subscriber)
    return "stopped"


# ---------------------------------------------------------------------------
# Threads


class SenseThread:
    """Runs one sense loop in a daemon thread and reports how it ended (or what it raised)."""

    def __init__(
        self,
        name: str,
        target: Callable[[threading.Event], str],
        on_exit: Callable[[str, str, Optional[BaseException]], None],
    ):
        self.name = name
        self._target = target
        self._on_exit = on_exit
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"tapo-pet-{name}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise RuntimeError(f"The {self.name} sense did not stop within {timeout:g}s")

    def _run(self) -> None:
        try:
            outcome = self._target(self._stop)
        except BaseException as exc:
            self._on_exit(self.name, "failed", exc)
            return
        self._on_exit(self.name, outcome, None)
