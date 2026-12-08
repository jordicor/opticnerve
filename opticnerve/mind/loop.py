"""The inner mind: a slow loop that lets a model decide what the pet does when nobody asks it anything.

Every few minutes (sooner after an event or right after turning the head) it builds the
pet's situation (real time, quiet hours, head position, light, presence, the house map
and diary, its own recent actions), sends it with one camera frame to a brain, and gets
one JSON decision back: what it sees, at most one action, an optional diary note.

The action "talk" opens a realtime conversation in which the pet speaks first (in 'live':
ConversationLoop.call). When the person is not in the picture it first looks for them
(mind/seek.py: a sweep of the room and one question to the brain), and turns to them.

The decision is validated here, never trusted: only known gestures, emotions and sounds,
positions clamped to the head's range, no sound or voice in quiet hours or without
someone around, and rare proactive speech. Accepted actions run through the pet engine
(PetEngine.perform) at low priority, so its own limits still apply (motion budget,
quiet hours, a sleeping head) and anything the pet senses preempts them.

The frame is sent to the brain and deleted; it is never stored. The map and the diary
keep house facts only (see mind/house.py).
"""

from __future__ import annotations

import base64
import json
import math
import threading
import time
import uuid
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .. import paths
from ..ai_json import parse_ai_json
from ..config import Config, parse_instant
from ..errors import ConfigError
from ..pet.hearing import db
from ..pet.rules import POSTURE_GESTURES, Step, format_window, time_in_window
from ..proc import computer_time
from ..ptz import clamp_position
from ..security import mask_secret, sanitize
from ..voice import spoken_text
from .camera_model import model_named
from .house import MAX_INTEREST, HouseDiary, HouseMap, clean_line
from .seek import LAST_SEEN_SECONDS, SEEK_SPEED, SEEK_TILT, Found, SeekError, Sweep, ask_brain, sweep_order

MIND_PRIORITY = 12  # above idle life (10), below every reaction to people
# Looking for someone to talk to is itself a reaction to people: above greetings (70), below a startle (85).
SEEK_PRIORITY = 75
# A behavior still running when the mind wants to look for someone: wait this long for it to end.
BUSY_WAIT_SECONDS = 15.0
DAY_INTERVAL_SECONDS = 90.0
NIGHT_INTERVAL_SECONDS = 240.0
# Right after turning the head, look again soon to note what is there now.
FOLLOW_UP_SECONDS = 25.0
# An event brings the next turn forward, but never closer than this to the previous one.
MIN_GAP_SECONDS = 20.0
SPEECH_COOLDOWN_SECONDS = 900.0
# A conversation opened on the pet's own initiative, at most this often.
TALK_COOLDOWN_SECONDS = 1800.0
MAX_TALK_CHARS = 300
TALK_SETTLE_SECONDS = 15.0
GREET_ABOUT = (
    "Someone in the house wants to talk with you: you looked for them and turned to them. Greet them warmly and briefly."
)
# For this long after quiet hours end, the first person of the house around may hear about the night (once).
MORNING_SUMMARY_MINUTES = 240
VISION_OFF = "image sharing was turned off: no pictures now"
NIGHT_NOT_HERE = "the night is told only to someone of the house, and nobody of the house is in view now"
# How long the mind waits for the pictures that tell who is in view (the stream shows a turn about 2 s late, the
# keyframes come every 2 s and two of them are needed) before it takes them for a guest.
HOUSEHOLD_WAIT_SECONDS = 8.0
# The latest notes, and the latest times someone was in view, that the night summary carries.
NIGHT_SUMMARY_NOTES = 5
DAY_LOOK_SPEED = 0.3
NIGHT_LOOK_SPEED = 0.15
MIN_LOOK_DISTANCE = 0.05
MAX_SAY_CHARS = 140
RECENT_ACTIONS = 6
RECENT_EVENTS = 8
RECENT_DIARY = 6
RECENT_LIGHT_CHANGES = 4
PERFORM_TIMEOUT_SECONDS = 120.0
# Consecutive brain failures (network, sign-in, nonsense) before the mind gives up, and the run with it.
MAX_FAILURES = 3
# A frame whose color channels differ less than this on average is the camera's infrared gray image.
NIGHT_VISION_COLOR = 0.02
DARK_BRIGHTNESS = 0.06
MODES = ("party", "practical", "guardian", "night")
ACTION_TYPES = ("look", "gesture", "emotion", "sound", "say", "talk", "scan", "check", "rest", "inspect_detail")
# The house is mapped again in the same light at most this often (the mind's scan action);
# a scan runs in one go, outside the motion budget, and may take minutes at the night speed.
SCAN_MIN_GAP_SECONDS = 30 * 60.0
SCAN_TIMEOUT_SECONDS = 600.0
# A scan or check frame is kept only when the head stands this close to its stop (a skipped look is not).
STOP_TOLERANCE = 0.08
# A check visits at most this many stops of the panorama (the ones with the places most worth watching).
CHECK_STOPS = 4
CHECK_MIN_INTEREST = 2
CHECK_SPEED = 0.6
# A conversation that opens gets this many of the latest sensed events.
CONVERSATION_EVENTS = 6
# Above this tilt the head looks into the ceiling band of the house map.
UP_TILT_LIMIT = 0.33
# Events that bring the next turn forward.
URGENT_EVENTS = frozenset({"person_arrived", "room_empty", "loud_noise", "light", "dark", "lens_clear"})
# Events the mind is told about. "called": someone talked to the pet (faced it or said its name) in a run without
# conversations ('live --mute'), and the pet answered with its head.
NOTED_EVENTS = URGENT_EVENTS | {"motion_start", "voice_activity", "face_close", "lens_blocked", "called"}
ACTIVITY_EVENTS = frozenset({"person_arrived", "motion_start", "voice_activity", "face_close", "loud_noise", "called"})
# 'live --mute': why the pet has no voice in this run.
MUTED_NOTE = (
    "this run is muted: you make no sound at all, no voice and no sounds; show yourself with your head "
    "(looks, gestures, emotions, whose sound is left out)"
)
# Light events that only mean the head now points somewhere brighter or darker, when they follow its own move.
VIEW_EVENTS = frozenset({"light", "dark"})
OWN_MOTION_SECONDS = 15.0

Log = Callable[[Dict[str, Any]], None]
Frame = Callable[[], bytes]
# Opens a conversation in which the pet speaks first, with what only the household may hear after the cue:
# "opening", or why not (ConversationLoop.call).
Call = Callable[[str, str], str]


class DecisionError(ValueError):
    """The brain's answer is not a usable decision."""


@dataclass(frozen=True)
class Catalog:
    """What the body can do, as names the brain may use."""

    gestures: Tuple[str, ...]
    emotions: Tuple[str, ...]
    sounds: Tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    mode: str
    see: str
    action: Dict[str, Any]
    diary: Optional[str]
    why: str
    interest: Optional[int] = None
    diary_kind: str = "note"


def load_catalog(config: Config) -> Catalog:
    from ..gestures import load_gestures
    from ..personas import active_persona
    from ..sounds import SOUND_NAMES

    gestures = tuple(sorted(name for name in load_gestures() if name not in POSTURE_GESTURES))
    return Catalog(gestures=gestures, emotions=tuple(sorted(active_persona(config).emotions)), sounds=tuple(SOUND_NAMES))


def mind_instructions(config: Config, catalog: Catalog) -> str:
    """The persona's own prompt followed by the inner-mind instructions in the pet's language."""
    from ..devices import capabilities
    from ..personas import active_persona, pet_name

    persona = active_persona(config)
    path = paths.data_file("mind") / f"instructions.{config.language}.md"
    if not path.is_file():
        raise ConfigError(f"The inner mind has no instructions for language '{config.language}': {path}")
    text = path.read_text(encoding="utf-8").strip()
    model = model_named(config.camera_model)
    left_pan = model.left_pan_limit
    text = text.replace("{left_pan}", f"{left_pan:+d}").replace("{right_pan}", f"{-left_pan:+d}")
    for key, names in (("gestures", catalog.gestures), ("emotions", catalog.emotions), ("sounds", catalog.sounds)):
        text = text.replace("{" + key + "}", ", ".join(names))
    body = capabilities(config)
    text = text.replace("{pan_span}", str(round(2 * abs(model.pan_deg))))
    text = text.replace("{tilt_min}", f"{body.tilt_range[0]:.4f}").replace("{tilt_max}", f"{body.tilt_range[1]:.4f}")
    text += "\n\n" + body.instructions(config)
    text += (
        '\n\nScan coverage: {"type":"scan","coverage":"quick"} keeps the usual two rows; '
        'coverage "full" covers this body\'s entire usable pan and tilt range, including ceiling and floor. '
        '"full_panorama" shows when a full reference was last saved in each light. When the room is quiet '
        "and nobody needs you, especially at night, choose a full scan if that lighting has no full reference. "
        "Do not repeat full scans routinely; use ordinary looks or quick scans for usual checks. "
        "Respect can_scan and asked_to_stay. A body without infrared cannot map a dark room. "
        '"orientation" is the local visual check at startup: matched means the view agrees with the map; '
        "misaligned means old directions are withheld and a new scan is needed; unknown or unchecked is "
        "unverified, not proof that the camera moved. Never invent a physical location from these results."
    )
    if body.digital_zoom:
        text += (
            '\nAdditional action: {"type":"inspect_detail","factor":2}. Use it for a centered subject'
            " whose details matter. The next observation includes the zoomed image; do not scan or"
            " infer identities from digital enlargement alone."
        )
    # The product the pet lives in (its profile) says what it is for, for its mind as for its conversations.
    product = f"\n\n{config.product_instructions}" if config.product_instructions else ""
    return persona.prompt(config.language, pet_name(config, persona)) + "\n\n" + text + product


def parse_decision(raw: str) -> Decision:
    try:
        data = parse_ai_json(raw)
    except ValueError as exc:
        raise DecisionError(str(exc)) from exc
    if not isinstance(data, dict):
        raise DecisionError("the answer is not a JSON object")
    action = data.get("action")
    if action is None:
        action = {"type": "rest"}
    if not isinstance(action, dict) or action.get("type") not in ACTION_TYPES:
        raise DecisionError(f"action.type must be one of {', '.join(ACTION_TYPES)}; got {action!r}")
    mode = data.get("mode")
    diary = data.get("diary")
    interest = data.get("interest")
    if isinstance(interest, bool) or not isinstance(interest, int) or not 0 <= interest <= MAX_INTEREST:
        interest = None
    return Decision(
        mode=mode if mode in MODES else "guardian",
        see=clean_line(data.get("see") or ""),
        action=action,
        diary=clean_line(diary) if isinstance(diary, str) and diary.strip() else None,
        why=clean_line(data.get("why") or ""),
        interest=interest,
        diary_kind=data.get("diary_kind") if data.get("diary_kind") in ("light", "dark", "dawn", "noise") else "note",
    )


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


def plan_action(
    action: Dict[str, Any],
    *,
    catalog: Catalog,
    quiet: bool,
    can_speak: bool,
    position: Tuple[float, float],
    allow_up: bool = False,
    places: Sequence[Dict[str, Any]] = (),
    muted: bool = False,
) -> Tuple[List[Step], Optional[str]]:
    """The engine steps for a decision's action, or why it is refused. Never trusts the brain.
    The ceiling is refused unless ``allow_up`` (something just happened: a noise may come from anywhere).
    ``muted``: no sound in this run (an emotion is only its gesture there)."""
    kind = action["type"]
    name = action.get("name")
    if kind == "rest":
        return [], None
    if kind == "look" and action.get("place") is not None:
        wanted = " ".join(str(action["place"]).lower().split())
        found = next((place for place in places if place["name"] == wanted), None)
        if found is None:
            return [], f"unknown place {action['place']!r}; use a name from places, or pan and tilt"
        action = {"type": "look", "pan": found["pan"], "tilt": found["tilt"]}
        allow_up = True
    if kind == "look":
        pan, tilt = _number(action.get("pan")), _number(action.get("tilt"))
        if pan is None or tilt is None:
            return [], "look needs numeric pan and tilt"
        pan, tilt = clamp_position(pan), clamp_position(tilt)
        if tilt > UP_TILT_LIMIT and not allow_up:
            return (
                [],
                f"nothing to watch on the ceiling: keep tilt at {UP_TILT_LIMIT} or lower unless something happened up there",
            )
        if max(abs(pan - position[0]), abs(tilt - position[1])) < MIN_LOOK_DISTANCE:
            return [], "the head is already there"
        speed = NIGHT_LOOK_SPEED if quiet else DAY_LOOK_SPEED
        return [Step("look", {"pan": round(pan, 3), "tilt": round(tilt, 3), "speed": speed})], None
    if kind in ("gesture", "emotion", "sound"):
        names = {"gesture": catalog.gestures, "emotion": catalog.emotions, "sound": catalog.sounds}[kind]
        if name not in names:
            return [], f"unknown {kind} {name!r}"
        if quiet:
            return [], "quiet hours: only slow looks, no gestures or sounds"
        if muted and kind == "sound":
            return [], MUTED_NOTE
        step_action = {"gesture": "gesture", "emotion": "express", "sound": "sound"}[kind]
        return [Step(step_action, name)], None
    # say
    if quiet:
        return [], "quiet hours: no voice"
    if not can_speak:
        return [], "speaking is not possible now (see can_speak)"
    text = spoken_text(str(action.get("text") or "")).replace("{", "").replace("}", "")
    if not text:
        return [], "say needs words (stage directions and emoji are not spoken)"
    if len(text) > MAX_SAY_CHARS:
        return [], f"too long to say aloud (max {MAX_SAY_CHARS} characters)"
    return [Step("say", text)], None


def check_talk(action: Dict[str, Any], *, quiet: bool, can_talk: bool) -> Tuple[Optional[str], Optional[str]]:
    """What the pet wants to say first in a conversation it opens, or why it may not. Never trusts the brain."""
    if quiet:
        return None, "quiet hours: no voice"
    if not can_talk:
        return None, "opening a conversation is not possible now (see can_talk)"
    about = clean_line(spoken_text(str(action.get("about") or "")), MAX_TALK_CHARS)
    if not about:
        return None, "talk needs an 'about': what you want to say first"
    return about, None


def talk_cue(about: str) -> str:
    """The written turn that makes the realtime model speak first (the pet already faces the person)."""
    return (
        "[Nobody has spoken yet: you open this conversation yourself, now, out loud. You are already facing the person: "
        "the latest picture shows them, so do not look for them, just talk. "
        f"What you want to say: {about} Keep it to one or two short sentences, then let them answer.]"
    )


def frame_light(jpeg: bytes) -> Tuple[str, float]:
    """("lit" | "night-vision" | "dark", mean brightness 0..1) of a camera frame."""
    from ..pet.senses import require_vision

    cv2, np = require_vision()
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Could not decode the camera frame")
    pixels = image.astype(np.float32) / 255.0
    brightness = float(pixels.mean())
    blue, green, red = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    color = float((np.abs(red - green) + np.abs(green - blue)).mean())
    if color >= NIGHT_VISION_COLOR:
        return "lit", round(brightness, 3)
    return ("night-vision" if brightness >= DARK_BRIGHTNESS else "dark"), round(brightness, 3)


def camera_frame(config: Config, video_source: Optional[str]) -> bytes:
    """One JPEG from the camera's sensor stream; the file is deleted at once."""
    from ..images import read_snapshot_image
    from ..media import snapshot

    path = paths.runtime_dir() / f"mind-{uuid.uuid4().hex}.jpg"
    try:
        snapshot(config, str(path), config.sensor_stream, video_source)
        _, data, mime_type = read_snapshot_image(path)
    finally:
        path.unlink(missing_ok=True)
    if mime_type != "image/jpeg":
        raise RuntimeError(f"The snapshot is {mime_type}, not a JPEG")
    return data


class StillOnDemand:
    """The still camera of a scan or a recheck, opened at the first stop the head reached (the engine's thread):
    a refused or stopped look takes none, nor recognition's stream that live lends it. Closed when the block
    ends, and never opened after, even by a look that outlived the wait."""

    def __init__(self, make: Callable[[], Any]):
        self._make = make
        self._lock = threading.Lock()
        self._stack = ExitStack()
        self._camera: Any = None
        self._ended = False

    def get(self) -> Any:
        with self._lock:
            if self._ended:
                raise RuntimeError("The still camera of this look is closed")
            if self._camera is None:
                self._camera = self._stack.enter_context(self._make())
            return self._camera

    def __enter__(self) -> "StillOnDemand":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        with self._lock:
            self._ended = True
            self._stack.close()


class InnerMind:
    """The inner-mind thread. observe_event() is safe from any thread (the pet engine calls it)."""

    def __init__(
        self,
        config: Config,
        *,
        body: Any,
        brain: Any,
        frame: Frame,
        log: Log,
        house_map: Optional[HouseMap] = None,
        diary: Optional[HouseDiary] = None,
        catalog: Optional[Catalog] = None,
        wall_clock: Optional[Callable[[], datetime]] = None,
        clock: Callable[[], float] = time.monotonic,
        day_interval: float = DAY_INTERVAL_SECONDS,
        night_interval: float = NIGHT_INTERVAL_SECONDS,
        greet: bool = False,
        watch: Any = None,
        panorama: Any = None,
        labeler: Optional[Callable[[], Callable[[bytes], List[Dict[str, Any]]]]] = None,
        sound: Any = None,
        muted: bool = False,
        still_camera: Optional[Callable[[], Any]] = None,
        vision: Any = None,
        initiative: Callable[[], bool] = lambda: True,
    ):
        """greet: the first turn looks for someone and opens a conversation (it needs a ``call``).
        ``watch`` (a FaceWatch fed by the vision sense) lets it look for someone before it talks.
        ``panorama`` (mind/panorama.Panorama) gives it places by name and the scan and check actions;
        ``labeler`` builds the model that boxes the things of a scan; ``sound`` (pet/hearing.SoundLevels)
        tells it how loud the house has been. ``muted`` ('live --mute'): it never speaks nor plays a sound.
        ``still_camera`` makes the full-resolution camera of a scan or a recheck (a context manager giving a
        panorama.StillCamera), by default one of its own on the body; live lends it recognition's stream.
        ``vision`` (realtime.VisionState) is the run's image sharing: while it is off ("close your eyes", --vision
        off) the mind takes no picture, sends none to its brain and scans nothing."""
        if day_interval < MIN_GAP_SECONDS or night_interval < MIN_GAP_SECONDS:
            raise ConfigError(f"Inner-mind intervals must be at least {MIN_GAP_SECONDS:g}s")
        self.config = config
        self._engine: Any = None
        self._call: Optional[Call] = None
        self._household: Optional[Callable[[], Optional[bool]]] = None
        self._initiative = initiative
        self._greet = greet
        self._body = body
        self._brain = brain
        self._frame = frame
        self._watch = watch
        self._panorama = panorama
        self._labeler = labeler
        self._sound = sound
        self._muted = muted
        self._vision = vision
        self._still_camera = still_camera or self._own_still_camera
        self._scan_tried: Dict[str, float] = {}
        self._check_result: Optional[Dict[str, Any]] = None
        self._check_images: List[bytes] = []
        self._detail_image: Optional[bytes] = None
        self._log_fn = log
        self.map = house_map or HouseMap(config.camera_profile)
        self.diary = diary or HouseDiary(config.camera_profile)
        self.catalog = catalog or load_catalog(config)
        self.instructions = mind_instructions(config, self.catalog)
        self._wall_clock = wall_clock or config.now
        self._clock = clock
        self._day_interval = day_interval
        self._night_interval = night_interval
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._events: Deque[Dict[str, Any]] = deque(maxlen=RECENT_EVENTS)
        self._urgent: Optional[str] = None
        self._last_activity: Optional[float] = None
        self._actions: Deque[Dict[str, Any]] = deque(maxlen=RECENT_ACTIONS)
        self._light: Optional[str] = None
        self._light_changes: Deque[Dict[str, Any]] = deque(maxlen=RECENT_LIGHT_CHANGES)
        self._last_speech: Optional[float] = None
        self._last_talk: Optional[float] = None
        # Where someone asked the head to stay at the end of a conversation (keep_post).
        self._post: Optional[Dict[str, Any]] = None
        self._quiet_until = 0.0
        self._last_view: Optional[Dict[str, str]] = None
        self._failures = 0
        self.turns = 0
        self.error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="tapo-inner-mind", daemon=False)

    # --- control -------------------------------------------------------------------------

    def attach(self, engine: Any, call: Optional[Call] = None, household: Optional[Callable[[], Optional[bool]]] = None) -> None:
        """The pet engine that runs the mind's actions (it is built after the mind: it calls observe_event),
        how to open a conversation in which the pet speaks first (none: no "talk"), and whether everyone in view
        is someone of this place it recognized (None while no picture tells; none: never): the night is theirs."""
        self._engine = engine
        self._call = call
        self._household = household

    def start(self) -> None:
        if self._engine is None:
            raise RuntimeError("Attach the pet engine before starting the inner mind")
        if self._greet and self._call is None:
            raise ConfigError("Greeting someone on start needs conversations (attach a call)")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def join(self, timeout: Optional[float] = None) -> None:
        """Wait for the loop; raises why it gave up, if it did."""
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"The inner mind did not stop within {timeout:g}s")
        if self.error is not None:
            raise self.error

    def keep_post(self, post: Optional[Tuple[float, float]]) -> None:
        """Where someone asked the head to stay in a conversation ("keep looking at the sofa until I say"), shown
        to the brain as "asked_to_stay"; None: a later conversation turned the head elsewhere, the post is over."""
        with self._lock:
            if post is None:
                self._post = None
            else:
                since = self._wall_clock().strftime("%H:%M")
                self._post = {"pan": round(post[0], 2), "tilt": round(post[1], 2), "since": since}

    def observe_event(self, event: Any) -> None:
        """Called by the pet engine for every sensed event."""
        kind = event.kind
        if kind not in NOTED_EVENTS:
            return
        if kind in VIEW_EVENTS and self._body.seconds_since_motion() < OWN_MOTION_SECONDS:
            return  # the head just turned toward a brighter or darker spot: not news
        noted: Dict[str, Any] = {"at": self._wall_clock().strftime("%H:%M"), "event": kind}
        if kind == "loud_noise" and event.data.get("rms") and event.data.get("floor"):
            noted["above_floor_db"] = round(db(event.data["rms"]) - db(event.data["floor"]))
        with self._lock:
            self._events.append(noted)
            if kind in ACTIVITY_EVENTS:
                self._last_activity = self._clock()
            if kind in URGENT_EVENTS:
                self._urgent = kind
                self._wake.set()

    # --- the loop --------------------------------------------------------------------------

    def _run(self) -> None:
        next_reason = "start"
        delay = 0.0
        last_turn: Optional[float] = None
        while not self._stop.is_set():
            if self._wait(delay, last_turn):
                return
            with self._lock:
                urgent, self._urgent = self._urgent, None
            reason = f"event:{urgent}" if urgent else next_reason
            last_turn = self._clock()
            try:
                if self._greet:
                    self._greet = False
                    looked = self.greet()
                else:
                    looked = self.turn(reason)
                self._failures = 0
            except DecisionError as exc:
                self._failures += 1
                self._remember_action({"type": "invalid"}, f"refused: your answer was not usable ({exc})", "")
                self._log("mind_invalid", error=str(exc), failures=self._failures)
                looked = False
            except Exception as exc:
                self._failures += 1
                self._log("mind_error", error=mask_secret(str(exc)) or type(exc).__name__, failures=self._failures)
                looked = False
            if self._failures >= MAX_FAILURES:
                self.error = RuntimeError(f"The inner mind failed {self._failures} times in a row; the run stops")
                self._log("mind_stopped", reason=str(self.error))
                # A guardian that no longer looks must not seem to keep watch: the whole run ends with this error.
                self._engine.stop()
                return
            next_reason = "after_look" if looked else "timer"
            delay = FOLLOW_UP_SECONDS if looked else (self._night_interval if self._quiet() else self._day_interval)

    def _wait(self, delay: float, last_turn: Optional[float]) -> bool:
        """Sleep until the delay passed or an urgent event arrived (but at least MIN_GAP after the last turn).
        True when stopped."""
        deadline = self._clock() + delay
        while True:
            if self._stop.is_set():
                return True
            now = self._clock()
            with self._lock:
                urgent = self._urgent is not None
            earliest = (last_turn + MIN_GAP_SECONDS) if last_turn is not None else now
            if now >= deadline or (urgent and now >= earliest):
                return False
            self._wake.clear()
            target = min(deadline, earliest) if urgent else deadline
            self._wake.wait(max(0.05, min(5.0, target - now)))

    def _sharing(self, revision: Optional[int]) -> bool:
        """Whether image sharing still allows what a turn captured at ``revision`` (always without a VisionState)."""
        return self._vision is None or self._vision.allows(revision)

    def turn(self, reason: str) -> bool:
        """One decision; True when the head turned somewhere new."""
        state = self._engine.state
        if state not in ("idle", "attentive") or self._clock() < self._quiet_until:
            self._log("mind_skip", reason=reason, pet_state="talking" if state in ("idle", "attentive") else state)
            return False
        if self._vision is not None and self._vision.mode == "off":
            self._log("mind_skip", reason=reason, vision="off")
            return False
        sharing = None if self._vision is None else self._vision.revision
        now = self._wall_clock()
        quiet = self._quiet()
        position = self._body.position()
        jpeg = self._frame()
        light, brightness = frame_light(jpeg)
        self._track_light(light, brightness, now, position)
        with self._lock:
            holding_post = self._post is not None
        recheck = None if holding_post else self._due_recheck(light, now)
        if recheck is not None:
            # A stop someone hid is due for another look: this turn is that look, not a decision.
            self._recheck(recheck, light, quiet, now, sharing)
            return True
        situation = self.situation(reason, now, quiet, position, light, brightness)
        images = [jpeg]
        with self._lock:
            check, check_images = self._check_result, self._check_images
            self._check_result, self._check_images = None, []
        if check is not None:
            situation["check"] = check
            if check_images:
                situation["images"] = "1: what you see now; 2: the most changed place when you scanned the house; 3: it now"
                images.extend(check_images)
        if self._detail_image is not None:
            situation["detail_image"] = {"image": len(images) + 1, "note": "Previous detail inspection; wide view restored"}
            images.append(self._detail_image)
            self._detail_image = None
        if not self._sharing(sharing):
            self._log("mind_skip", reason=reason, vision="turned off")
            return False
        started = self._clock()
        raw = self._brain.think(
            self.instructions,
            json.dumps(situation, ensure_ascii=False),
            [base64.b64encode(image).decode("ascii") for image in images],
        )
        seconds = round(self._clock() - started, 2)
        del jpeg, images
        if not self._sharing(sharing):
            self._log("mind", reason=reason, result=f"refused: {VISION_OFF}", seconds=round(seconds, 2))
            return False
        decision = parse_decision(raw)
        self.turns += 1
        with self._lock:
            self._last_view = {"at": now.strftime("%H:%M"), "mode": decision.mode, "see": decision.see}
        if decision.see:
            self.map.record(position[0], position[1], decision.see, light, now, decision.interest)
        if decision.diary:
            self.diary.append(decision.diary, now, pan=position[0], tilt=position[1], kind=decision.diary_kind)
        result: Optional[str] = None
        steps: List[Step] = []
        refused = None
        detail_ready = False
        if decision.action["type"] in ("scan", "check", "inspect_detail") and not self._sharing(sharing):
            refused = VISION_OFF
        elif decision.action["type"] == "talk":
            about, refused = check_talk(decision.action, quiet=quiet, can_talk=situation["can_talk"])
            if about is not None:
                find = decision.action.get("in_view") is not True
                result = self._talk(about, find=find, now=now, told_night="night_summary" in situation, sharing=sharing)
        elif decision.action["type"] == "scan":
            result = self._scan(quiet=quiet, light=light, coverage=decision.action.get("coverage", "quick"), sharing=sharing)
        elif decision.action["type"] == "check":
            result = self._check(quiet=quiet, light=light)
        elif decision.action["type"] == "inspect_detail":
            from ..devices import capabilities

            factor = _number(decision.action.get("factor", 2))
            if not capabilities(self.config).digital_zoom:
                refused = "this body has no digital zoom"
            elif factor is None or not 1 <= factor <= 4:
                refused = "digital zoom factor must be from 1 to 4"
            else:

                def capture_detail(index: int) -> bool:
                    self._detail_image = self._body.inspect_detail(factor)
                    return True

                # It stays where it looks: a look step for its body to hold, with the speed every look step needs.
                speed = NIGHT_LOOK_SPEED if quiet else DAY_LOOK_SPEED
                step = Step("look", {"pan": position[0], "tilt": position[1], "speed": speed})
                result = self._perform("mind-detail", [step], after_step=capture_detail)
                detail_ready = not result
        else:
            steps, refused = plan_action(
                decision.action,
                catalog=self.catalog,
                quiet=quiet,
                can_speak=situation["can_speak"],
                position=position,
                allow_up=reason.startswith("event:"),
                places=self._panorama.places() if self._panorama is not None else (),
                muted=self._muted or not self._initiative(),
            )
            # The night is said aloud only while someone of the house is still in view.
            if "night_summary" in situation and any(step.action == "say" for step in steps) and not self._household_in_view():
                steps, refused = [], NIGHT_NOT_HERE
        if refused:
            result = f"refused: {refused}"
        looked = detail_ready
        if steps:
            handle = self._engine.perform(f"mind-{decision.action['type']}", steps, MIND_PRIORITY)
            if isinstance(handle, str):
                result = f"refused: the pet is {handle}"
            else:
                outcome = handle.wait(PERFORM_TIMEOUT_SECONDS)
                result, looked = self._outcome_text(outcome, steps[0])
                if steps[0].action == "say" and result == "done":
                    self._last_speech = self._clock()
                    if "night_summary" in situation:
                        self.diary.append(f"told the night: {steps[0].value}", now, kind="morning")
        result = result or "done"
        self._remember_action(decision.action, result, decision.why)
        self._log(
            "mind",
            reason=reason,
            seconds=seconds,
            mode=decision.mode,
            position=[round(position[0], 3), round(position[1], 3)],
            light=light,
            brightness=brightness,
            see=decision.see,
            interest=decision.interest,
            action=decision.action,
            result=result,
            diary=decision.diary,
            why=decision.why,
            # How loud the room was (floor and peaks), as the mind saw it: tells a quiet room from a deaf microphone.
            sound=situation.get("sound"),
        )
        return looked

    def situation(
        self, reason: str, now: datetime, quiet: bool, position: Tuple[float, float], light: str, brightness: float
    ) -> Dict[str, Any]:
        model = model_named(self.config.camera_model)
        # The situation reports angles relative to center, using this body's actual travel.
        pan_degrees, tilt_degrees = round(position[0] * model.pan_deg), round(position[1] * model.tilt_deg)
        conditions = self._engine.conditions()
        present = bool(conditions.get("present"))
        with self._lock:
            events = list(self._events)
            last_activity = self._last_activity
            actions = list(self._actions)
            light_changes = list(self._light_changes)
            post = None if self._post is None else dict(self._post)
        can_speak, speech_note = self._can_speak(quiet, present)
        can_talk, talk_note = self._can_talk(can_speak, speech_note)
        situation: Dict[str, Any] = {
            "reason": reason,
            "time": now.strftime("%H:%M"),
            "weekday": now.strftime("%A"),
            "quiet_hours": quiet,
            "head": {
                "pan": round(position[0], 2),
                "tilt": round(position[1], 2),
                "degrees": {"pan": pan_degrees, "tilt": tilt_degrees},
            },
            "light": light,
            "brightness": brightness,
            "light_changes": light_changes,
            "someone_present": present,
            "minutes_since_activity": None if last_activity is None else round((self._clock() - last_activity) / 60.0),
            "recent_events": events,
            "unexplored_zones": self.map.unexplored() if not self._has_panorama() else [],
            "house_map": [
                {key: zone[key] for key in ("pan", "tilt", "note", "interest", "light", "seen") if key in zone}
                for zone in self.map.known()
            ],
            "recent_actions": actions,
            "recent_diary": [{"at": entry["at"][11:16], "text": entry["text"]} for entry in self.diary.recent(RECENT_DIARY)],
            "can_speak": can_speak,
            "can_talk": can_talk,
            "can_scan": self._panorama is not None and self._labeler is not None,
        }
        # The moves its own looks and gestures may still make this hour (idle life's share of the budget).
        moves, wait = self._engine.moves_left()
        situation["moves_left"] = moves
        if not moves and wait is not None:
            situation["next_move_in_minutes"] = max(1, math.ceil(wait / 60.0))
        if self._sound is not None:
            situation["sound"] = self._sound.summary()
        if self._panorama is not None:
            situation["panorama"] = self._panorama.references()
            situation["full_panorama"] = self._panorama.full_references()
            situation["orientation"] = self._panorama.orientation
            if self._panorama.orientation["status"] == "misaligned":
                situation["house_map"] = []
            if self._has_panorama():
                situation["places"] = [
                    {key: place[key] for key in ("name", "pan", "tilt", "interest")} for place in self._panorama.places()
                ]
        if self.config.quiet_hours is not None:
            situation["quiet_hours_window"] = format_window(self.config.quiet_hours)
        if post is not None:
            situation["asked_to_stay"] = post
        if speech_note:
            situation["speech_note"] = speech_note
        if talk_note and talk_note != speech_note:
            situation["talk_note"] = talk_note
        if present and self._night_summary_due(now, quiet) and self._household_in_view():
            situation["night_summary"] = self._night_summary(now)
        return situation

    def greet(self) -> bool:
        """Look for someone and open a conversation in which the pet greets them first (live --greet).

        The night is told too when it is due. Logs a "mind_greet" record; never turns on its own after."""
        now = self._wall_clock()
        quiet = self._quiet()
        if quiet or not self._initiative():
            self._log("mind_greet", result="refused: quiet hours: no voice")
            return False
        if self._vision is not None and self._vision.mode == "off":
            self._log("mind_greet", result="refused: image sharing is off: the pet does not look for anyone")
            return False
        sharing = None if self._vision is None else self._vision.revision
        night = self._night_summary_due(now, quiet)
        result = self._talk(GREET_ABOUT, find=True, now=now, told_night=False, night_if_household=night, sharing=sharing)
        self._log("mind_greet", result=result)
        return False

    def conversation_notes(self) -> List[str]:
        """What the inner mind knows now, for the instructions of a conversation that opens."""
        with self._lock:
            view = dict(self._last_view) if self._last_view else None
            events = list(self._events)[-CONVERSATION_EVENTS:]
        lines: List[str] = []
        if view is not None:
            lines.append(f"Your inner mind's latest look ({view['at']}): mode {view['mode']}; it saw: {view['see']}")
        if events:
            lines.append(
                "What your senses noticed lately: "
                + "; ".join(f"{event['at']} {event['event'].replace('_', ' ')}" for event in events)
            )
        return lines

    # --- the panorama ---------------------------------------------------------------------------

    def _own_still_camera(self) -> Any:
        from .panorama import StillCamera

        return StillCamera(self.config, self._body)

    def _has_panorama(self) -> bool:
        return self._panorama is not None and self._panorama.exists and self._panorama.orientation["status"] != "misaligned"

    def _scan(self, *, quiet: bool, light: str, coverage: str = "quick", sharing: Optional[int] = None) -> str:
        """The whole house in one go, outside the motion budget: one full-resolution still per stop, kept
        as the reference of the light it is seen in, the things in it named by the labeler. People are
        kept too: the stops they were in are rechecked later, and their presence goes to the diary."""
        from ..pet.faces import yunet_detector
        from .panorama import (
            REFERENCES,
            SCAN_COVERAGES,
            SCAN_SPEED,
            capture_stop,
            map_scan,
            scan_approaches,
            scan_light,
            scan_stops,
        )

        if self._panorama is None or self._labeler is None:
            return "refused: panorama capture is disabled for this run"
        if coverage not in SCAN_COVERAGES:
            return "refused: scan coverage must be quick or full"
        if light not in REFERENCES:
            return "refused: too dark to see anything (the camera's night vision is off)"
        since = self._since_scan(light)
        if since is not None and since < SCAN_MIN_GAP_SECONDS and self._panorama.orientation["status"] != "misaligned":
            return f"refused: the house was mapped in this light {round(since / 60)} minutes ago"
        # Counts the people at each stop (to look again once they left); with --no-faces the labeler's boxes do.
        detector = None if self._watch is None else yunet_detector()
        start = self._body.position()[0]
        stops = scan_stops(start, self._panorama.model(), coverage=coverage)
        ways = scan_approaches(stops, start)
        tiles: List[Any] = []
        errors: List[BaseException] = []
        speed = NIGHT_LOOK_SPEED if quiet else SCAN_SPEED
        steps = [Step("look", {"pan": pan, "tilt": tilt, "speed": speed}) for pan, tilt in stops]
        with StillOnDemand(self._still_camera) as camera:

            def capture(index: int) -> bool:
                pan, tilt = stops[index]
                if not self._at(pan, tilt) or not self._sharing(sharing):
                    return False  # the look did not happen (the frame would be of somewhere else), or eyes closed
                try:
                    tiles.append(capture_stop(camera.get(), pan, tilt, ways[index], detector))
                except Exception as exc:  # raised again below, on the mind's own thread
                    errors.append(exc)
                    return False
                return True

            why = self._perform("mind-scan", steps, kind="survey", timeout=SCAN_TIMEOUT_SECONDS, after_step=capture)
        if errors:
            raise errors[0]
        if why:
            return f"not done: {why}"
        self._scan_tried[light] = self._clock()
        if not self._sharing(sharing):
            return f"not done: {VISION_OFF}"
        seen = scan_light(tiles)
        if seen not in REFERENCES:
            return "not done: too dark to see anything"
        started = self._clock()
        model = self._panorama.model()
        labeler = self._labeler()

        def label(picture: bytes) -> List[Dict[str, Any]]:
            # Image sharing may close while the stops are labeled: the ones left are not sent.
            return labeler(picture) if self._sharing(sharing) else []

        results, places, refined = map_scan(tiles, label, model)
        if not self._sharing(sharing):
            return f"not done: {VISION_OFF}"
        now = self._wall_clock()
        moved = self._panorama.orientation["status"] == "misaligned"
        self._panorama.save_scan(results, places, refined, now=now, coverage=coverage)
        if moved:
            self.map.clear()
        occupied = [result for result in results if result.people]
        for result in occupied:
            self._note_presence(result.people, result.tile.pan, result.tile.tilt, now, "during the scan")
        self._log(
            "mind_scan",
            light=seen,
            stops=len(results),
            coverage=coverage,
            with_people=len(occupied),
            places=[place["name"] for place in places],
            refined=refined,
            process_seconds=round(self._clock() - started, 1),
        )
        return f"done: {len(places)} places mapped, {REFERENCES[seen]} panorama kept" + (
            f"; {len(occupied)} stops had someone in view and will be looked at again later" if occupied else ""
        )

    def _note_presence(self, people: int, pan: float, tilt: float, now: datetime, during: str) -> None:
        """Someone was in view: written by the code (never who), for the morning and the owner's modes."""
        who = "someone" if people == 1 else f"{people} people"
        self.diary.append(f"{who} in view {during}", now, pan=pan, tilt=tilt, kind="presence")

    def _due_recheck(self, light: str, now: datetime) -> Optional[Dict[str, Any]]:
        if self._panorama is None or self._labeler is None or not self._has_panorama():
            return None
        from .panorama import REFERENCES

        if light not in REFERENCES:
            return None
        return self._panorama.due_recheck(light, now)

    def _recheck(self, stop: Dict[str, Any], light: str, quiet: bool, now: datetime, sharing: Optional[int] = None) -> str:
        """Look again at a stop someone hid during the scan: still there, try later; gone, that stop of the
        reference is taken again (with what the person hid)."""
        from ..pet.faces import yunet_detector
        from .panorama import SCAN_SPEED, capture_stop, decode, label_images, split_boxes

        index = stop["index"]
        tiles: List[Any] = []
        errors: List[BaseException] = []
        current = self._body.position()[0]
        way = 0 if stop["pan"] == current else (1 if stop["pan"] > current else -1)
        speed = NIGHT_LOOK_SPEED if quiet else SCAN_SPEED
        with StillOnDemand(self._still_camera) as camera:

            def capture(_: int) -> bool:
                if not self._at(stop["pan"], stop["tilt"]) or not self._sharing(sharing):
                    return False
                try:
                    detector = None if self._watch is None else yunet_detector()
                    tiles.append(capture_stop(camera.get(), stop["pan"], stop["tilt"], way, detector))
                except Exception as exc:  # raised again below, on the mind's own thread
                    errors.append(exc)
                    return False
                return True

            step = Step("look", {"pan": stop["pan"], "tilt": stop["tilt"], "speed": speed})
            why = self._perform("mind-recheck", [step], kind="survey", after_step=capture)
        if errors:
            raise errors[0]
        if why or not tiles:
            self._log("mind_recheck", stop=index, result=f"not done: {why or 'no frame'}")
            return f"not done: {why or 'no frame'}"
        if not self._sharing(sharing):
            self._log("mind_recheck", stop=index, result=f"not done: {VISION_OFF}")
            return f"not done: {VISION_OFF}"
        tile = tiles[0]
        objects: List[Dict[str, Any]] = []
        if not tile.faces:
            labeler = self._labeler()
            # Image sharing may close while the labeler is made ready: then the picture is not sent.
            objects = label_images([decode(tile.jpeg)], lambda picture: labeler(picture) if self._sharing(sharing) else [])[0]
        if not self._sharing(sharing):
            self._log("mind_recheck", stop=index, result=f"not done: {VISION_OFF}")
            return f"not done: {VISION_OFF}"
        _, persons = split_boxes(objects)
        people = max(tile.faces, len(persons))
        if people or tile.light != light:
            # Still someone there (or the light changed): another try later.
            if people:
                self._note_presence(people, stop["pan"], stop["tilt"], now, "again at a recheck")
            due = self._panorama.recheck_failed(light, index, now)
            self._log("mind_recheck", stop=index, people=people, light=tile.light, next=due)
            return "someone is still there"
        refreshed = self._panorama.refresh_stop(light, index, tile, objects, now=now)
        self._log("mind_recheck", stop=index, people=0, refreshed=refreshed)
        return "done: the stop is clear and taken again"

    def _since_scan(self, light: str) -> Optional[float]:
        """Seconds since the house was last mapped (or tried) in ``light``; None when never."""
        ages = []
        tried = self._scan_tried.get(light)
        if tried is not None:
            ages.append(self._clock() - tried)
        captured = self._panorama.reference_captured(light)
        if captured is not None:
            ages.append((self._wall_clock() - parse_instant(captured, self._panorama.path)).total_seconds())
        return min(ages) if ages else None

    def _at(self, pan: float, tilt: float) -> bool:
        position = self._body.position()
        return abs(position[0] - pan) <= STOP_TOLERANCE and abs(position[1] - tilt) <= STOP_TOLERANCE

    def _check(self, *, quiet: bool, light: str) -> str:
        """Visit the stops of the places most worth watching and compare them with the panorama of the same light."""
        from ..pet.pictures import fresh_frame, jpeg
        from .panorama import REFERENCES

        if not self._has_panorama():
            return "refused: no panorama yet (scan first)"
        if light not in REFERENCES:
            return "refused: too dark to see anything (the camera's night vision is off)"
        reference = self._panorama.stops(light)
        if not reference:
            return f"refused: no {REFERENCES[light]} panorama to compare with yet; map the house in this light first (scan)"
        places = [place for place in self._panorama.places() if place["interest"] >= CHECK_MIN_INTEREST]
        wanted = {tuple(place["seen_from"]) for place in places}
        stops = [stop for stop in reference if (stop["pan"], stop["tilt"]) in wanted][:CHECK_STOPS]
        if not stops:
            return f"refused: none of the places worth checking is in the {REFERENCES[light]} panorama"
        results: List[Dict[str, Any]] = []
        frames: List[Any] = []
        errors: List[BaseException] = []

        def compare(index: int) -> bool:
            if not self._at(stops[index]["pan"], stops[index]["tilt"]):
                return False  # the look did not happen
            try:
                _, frame = fresh_frame(self._body)
                results.append(self._panorama.change_at(stops[index], frame))
                frames.append(frame)
            except Exception as exc:  # raised again below, on the mind's own thread
                errors.append(exc)
                return False
            return True

        speed = NIGHT_LOOK_SPEED if quiet else CHECK_SPEED
        steps = [Step("look", {"pan": stop["pan"], "tilt": stop["tilt"], "speed": speed}) for stop in stops]
        why = self._perform("mind-check", steps, after_step=compare)
        if errors:
            raise errors[0]
        if not results:
            return f"not done: {why}"
        changed = [{"place": name, "change": value} for result in results for name, value in result["places"].items()]
        changed.sort(key=lambda item: -item["change"])
        most = max(range(len(results)), key=lambda index: results[index]["change"])
        compared_with = f"{REFERENCES[light]} panorama of {str(self._panorama.reference_captured(light))[:16]}"
        with self._lock:
            self._check_result = {"stops": len(results), "compared_with": compared_with, "places": changed[:8]}
            self._check_images = [self._panorama.stop_jpeg(stops[most]), jpeg(frames[most])]
        self._log("mind_check", light=light, stops=len(results), changed=changed[:8])
        top = changed[0] if changed else None
        return f"done: compared with the {compared_with}" + (f"; most changed: {top['place']} ({top['change']})" if top else "")

    # --- talking -----------------------------------------------------------------------------

    def _talk(
        self,
        about: str,
        *,
        find: bool,
        now: datetime,
        told_night: bool,
        night_if_household: bool = False,
        sharing: Optional[int] = None,
    ) -> str:
        """Open a conversation in which the pet speaks first; when ``find``, look for the person first (only while
        image sharing still allows what the turn saw at ``sharing``). ``told_night``: ``about`` tells the night;
        ``night_if_household``: it is added once the person faced is someone of the house (the greeting on start)."""
        if self._call is None:
            return "refused: there are no conversations in this run"
        if find:
            if not self._sharing(sharing):
                return f"refused: {VISION_OFF}"
            pan, why = self._seek(sharing)
            if pan is None:
                return f"not done: {why}; the conversation did not open"
        if told_night and not self._household_in_view():
            return f"refused: {NIGHT_NOT_HERE}"
        night = ""
        if night_if_household and self._household_in_view():
            summary = json.dumps(self._night_summary(now), ensure_ascii=False)
            # Only if they are still the household's when it opens (the conversation checks).
            night = f" [Then tell them in one or two sentences what you noticed during the night: {summary}]"
            told_night = True
        status = self._call(talk_cue(about), night)
        if status != "opening":
            return f"refused: the conversation could not open ({status})"
        self._last_speech = self._last_talk = self._clock()
        # The conversation takes the body a moment later; no turn of the mind in between.
        self._quiet_until = self._clock() + TALK_SETTLE_SECONDS
        if told_night:
            self.diary.append("told the night in a conversation", now, kind="morning")
        return "done: the conversation opens and you speak first"

    def _seek(self, sharing: Optional[int] = None) -> Tuple[Optional[float], str]:
        """Find someone and face them: (pan, "") or (None, why not). Faces first; the brain only if none showed,
        and only while image sharing still allows it."""
        if self._watch is None:
            return None, "there is no face detection in this run"
        started = self._clock()
        model = model_named(self.config.camera_model)
        sweep = Sweep(self._body, self._watch, model=model, snapshot=self._frame, clock=self._clock)
        found = sweep.in_view()
        stops: Tuple[float, ...] = ()
        if found is None:
            last = self._watch.last_seen()
            recent = last is not None and last.head is not None and self._watch.age(last) <= LAST_SEEN_SECONDS
            stops = sweep_order(self._body.position()[0], last.head[0] if recent else None)  # type: ignore[union-attr]
            errors: List[BaseException] = []

            def check(index: int) -> bool:
                if not self._at(stops[index], SEEK_TILT):
                    return False  # the head did not get there (no moves left): its picture would be another place
                try:
                    return not sweep.check(stops[index])
                except Exception as exc:  # raised again below, on the mind's own thread
                    errors.append(exc)
                    return False

            steps = [Step("look", {"pan": pan, "tilt": SEEK_TILT, "speed": SEEK_SPEED}) for pan in stops]
            why = self._perform("mind-seek", steps, after_step=check)
            if errors:
                raise errors[0]
            found = sweep.found
            if found is None and why:
                self._log("mind_seek", stops=list(stops), result=f"not done: {why}")
                return None, why
        brain_seconds = None
        if found is None:
            thinking = self._clock()
            try:
                if not self._sharing(sharing):
                    return None, VISION_OFF
                index = ask_brain(self._brain, sweep.stops, sweep.pictures, model)
            except SeekError as exc:
                raise DecisionError(f"seek: {exc}") from exc
            brain_seconds = round(self._clock() - thinking, 2)
            if index is not None:
                found = Found(pan=sweep.stops[index], tilt=SEEK_TILT, picture=sweep.pictures[index], how="brain")
        if found is None:
            self._log("mind_seek", stops=list(stops), person=None, brain_seconds=brain_seconds)
            return None, "nobody in sight after looking around"
        why = self._perform("mind-face", [Step("look", {"pan": found.pan, "tilt": found.tilt, "speed": SEEK_SPEED})])
        self._log(
            "mind_seek",
            stops=list(sweep.stops),
            found_by=found.how,
            pan=found.pan,
            tilt=found.tilt,
            brain_seconds=brain_seconds,
            seconds=round(self._clock() - started, 2),
            result=f"not done: {why}" if why else "facing them",
        )
        return (None, why) if why else (found.pan, "")

    def _perform(
        self,
        name: str,
        steps: Sequence[Step],
        *,
        kind: str = "responsive",
        timeout: float = PERFORM_TIMEOUT_SECONDS,
        **options: Any,
    ) -> str:
        """Run steps above greetings and wait: "" when done, or why not. ``kind`` "responsive" (for someone
        around) moves within the whole motion budget, "survey" (mapping the house) outside it."""
        handle = self._engine.perform(name, steps, SEEK_PRIORITY, kind=kind, **options)
        if handle == "busy" and self._engine.wait_until_idle(BUSY_WAIT_SECONDS):
            handle = self._engine.perform(name, steps, SEEK_PRIORITY, kind=kind, **options)
        if isinstance(handle, str):
            return f"the pet is {handle}"
        outcome = handle.wait(timeout)
        if outcome is None:
            return "the body did not finish in time"
        for entry in outcome.get("steps", []):
            if "skipped" in entry:
                return f"the body refused ({entry['skipped']})"
        if outcome.get("outcome") != "done":
            return f"the body stopped ({outcome.get('outcome')})"
        return ""

    # --- helpers ---------------------------------------------------------------------------

    def _quiet(self) -> bool:
        window = self.config.quiet_hours
        now = self._wall_clock()
        return window is not None and time_in_window(now.hour * 60 + now.minute, window)

    def _household_in_view(self) -> bool:
        """Whether everyone in view is someone of this place the pet recognized (what the house noticed is theirs,
        AGENTS.md rule 5): asked until a picture tells, at most HOUSEHOLD_WAIT_SECONDS; a guest otherwise."""
        if self._household is None:
            return False
        deadline = self._clock() + HOUSEHOLD_WAIT_SECONDS
        while True:
            answer = self._household()
            if answer is not None:
                return answer
            if self._clock() >= deadline or self._stop.wait(0.5):
                return False

    def _night_summary_due(self, now: datetime, quiet: bool) -> bool:
        """The first hours after quiet hours ended today, until the night was told (a "morning" diary entry).

        Read from the diary, so a restart in between neither loses nor repeats it."""
        window = self.config.quiet_hours
        if window is None or quiet:
            return False
        since_end = (now.hour * 60 + now.minute - window[1]) % (24 * 60)
        if since_end >= MORNING_SUMMARY_MINUTES:
            return False
        today = now.strftime("%Y-%m-%d")
        return not any(entry.get("kind") == "morning" and entry["at"].startswith(today) for entry in self.diary.entries())

    def _can_speak(self, quiet: bool, present: bool) -> Tuple[bool, Optional[str]]:
        if self._muted or not self._initiative():
            return False, MUTED_NOTE
        if quiet:
            return False, "quiet hours"
        if not present:
            return False, "nobody is around to hear you"
        if self._last_speech is not None and self._clock() - self._last_speech < SPEECH_COOLDOWN_SECONDS:
            return False, "you spoke a little while ago; let a while pass"
        return True, None

    def _can_talk(self, can_speak: bool, speech_note: Optional[str]) -> Tuple[bool, Optional[str]]:
        if self._call is None:
            return False, "there are no conversations in this run"
        if not can_speak:
            return False, speech_note
        if self._last_talk is not None and self._clock() - self._last_talk < TALK_COOLDOWN_SECONDS:
            return False, "you opened a conversation a little while ago; let a while pass"
        return True, None

    def _track_light(self, light: str, brightness: float, now: datetime, position: Tuple[float, float]) -> None:
        previous, self._light = self._light, light
        if previous is None or previous == light:
            return
        change = {"at": now.strftime("%H:%M"), "from": previous, "to": light, "brightness": brightness}
        with self._lock:
            self._light_changes.append(change)
        # Written by the code, not the model: a reliable time for the morning (dawn, a lamp switched on).
        self.diary.append(
            f"light changed from {previous} to {light} (brightness {brightness})",
            now,
            pan=position[0],
            tilt=position[1],
            kind="light",
        )
        # change["at"] is only HH:MM, for the brain: the record keeps its full time.
        self._log("mind_light", **{key: value for key, value in change.items() if key != "at"})

    def _night_summary(self, now: datetime) -> Dict[str, Any]:
        """What the diary holds since the last quiet hours began, before midnight too: the light changes, when
        someone was in view (never who a stranger was) and the latest notes."""
        start, end = self.config.quiet_hours  # due only with quiet hours
        since_end = (now.hour * 60 + now.minute - end) % (24 * 60)
        began = (now - timedelta(minutes=since_end + (end - start) % (24 * 60))).replace(second=0, microsecond=0)
        entries = [
            {"at": entry["at"][11:16], "text": entry["text"], "kind": entry.get("kind")}
            for entry in self.diary.entries()
            if parse_instant(entry["at"], self.diary.path) >= began
        ]

        def of(kind: str) -> List[Dict[str, str]]:
            return [{"at": entry["at"], "text": entry["text"]} for entry in entries if entry["kind"] == kind]

        in_view = of("presence")
        return {
            "light_changes": of("light"),
            "in_view": in_view[-NIGHT_SUMMARY_NOTES:],
            "times_in_view": len(in_view),
            "notes": of("note")[-NIGHT_SUMMARY_NOTES:],
            "zones_known": len(self.map.known()),
        }

    def _outcome_text(self, outcome: Optional[Dict[str, Any]], step: Step) -> Tuple[str, bool]:
        if outcome is None:
            return "unknown: the body did not finish in time", False
        if outcome.get("outcome") != "done":
            return f"not done: {outcome.get('outcome')}", False
        for entry in outcome.get("steps", []):
            if "skipped" in entry:
                return f"refused: {entry['skipped']}", False
            skipped = (entry.get("result") or {}).get("motion_skipped")
            if skipped:  # an emotion without a move left: only its sound, and in a muted run nothing at all
                return (f"refused: {skipped}" if self._muted else f"only its sound: {skipped}"), False
        if step.action == "look":
            steps = outcome.get("steps") or [{}]
            position = (steps[0].get("result") or {}).get("position")
            return (f"done, head now at {position}" if position else "done"), True
        return "done", False

    def _remember_action(self, action: Dict[str, Any], result: str, why: str) -> None:
        compact = {key: action[key] for key in ("type", "name", "pan", "tilt", "text", "about", "in_view") if key in action}
        with self._lock:
            self._actions.append({"at": self._wall_clock().strftime("%H:%M"), "action": compact, "result": result, "why": why})

    def _log(self, record_type: str, **fields: Any) -> None:
        self._log_fn(sanitize({"type": record_type, "at": computer_time(), **fields}))
