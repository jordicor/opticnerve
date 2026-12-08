"""'live': the pet and realtime conversations in one process, handing the body back and forth.

  pet engine     runs all the time on the main thread: cheap local senses, rules and mood
                 (pet/engine.py). Its "I hear you" rules are left out: a voice opens a conversation
  conversations  a worker thread waits at a voice gate on the same microphone stream. When someone
                 speaks it pauses the pet while the provider connects, talks, and after the idle
                 timeout (or a goodbye) hands the body back to the pet and waits again. Quiet hours
                 and a used-up daily budget keep it waiting; the pet goes on meanwhile. The inner
                 mind may also open it without a voice (call()): then the pet speaks first
  shared voice   one VoiceBus carries the pet's sounds and the model's voice to the camera speaker,
                 so neither cuts the other. It is attached to the camera only while something plays
                 and detached after DETACH_IDLE_SECONDS of silence
  attention      a voice opens a conversation only when it is for the pet: someone faces the camera
                 while talking, or says the pet's name (with a local STT); voices in the room that
                 are not for it open nothing. 'live --open-on name' counts only the name (a TV on)
  discreet       'live --discreet': the pet engine and the inner mind make no sound of their own
                 (DiscreetBody); only conversations speak
  gaze           during a conversation the head keeps the face of whoever talks in the middle of
                 the picture (GazeKeeper), from the vision sense's face checks
  muted          'live --mute' has no conversations and no voice: a voice for the pet gets an
                 answer of the head instead (SilentReplies), and the body plays no sound

Every failure (provider, camera, go2rtc) ends the whole run with that error; nothing restarts.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import queue
import random
import subprocess
import threading
import time
import wave
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from . import memory, paths
from .config import Config
from .errors import ConfigError
from .files import write_atomic
from .mind.camera_model import CameraModel
from .pet.faces import FaceWatch, face_direction
from .pet.pictures import STREAM_LAG_SECONDS
from .pet.rules import RuleSet, time_in_window
from .pet.senses import Event
from .proc import computer_time, missing_executable_error
from .realtime import VisionState
from .realtime import budget as usage
from .realtime.session import (
    IGNORED_LOG_SECONDS,
    MIC_QUEUE_CHUNKS,
    NAME_LISTEN_SECONDS,
    RealtimeSession,
    VoiceGate,
    asking_line,
    chunk_ms,
    unsaid_lines,
)
from .realtime.tools import SOUND_MIX_GAIN, scale_pcm16
from .security import mask_secret, sanitize
from .voice import plain_words

# The camera speaker stays attached this long after the last sound, so quick replies do not re-attach.
DETACH_IDLE_SECONDS = 30.0
DETACH_POLL_SECONDS = 0.5
# The pet's voice volume, as a percent of the configured speaker volume (VoiceVolume), and where it is kept.
MIN_VOICE_PERCENT = 5
MAX_VOICE_PERCENT = 100
VOICE_VOLUME_FILE = "voice-volume.json"
# Let the camera open its speaker while the idle publisher is already sending silence.
ATTACH_LEAD_IN_SECONDS = 0.25
CLIP_CACHE_LIMIT = 256
DECODE_TIMEOUT_SECONDS = 30
BUDGET_POLL_SECONDS = 60.0
# The conversation replaces the pet's own reaction to a voice.
CONVERSATION_TRIGGERS = ("voice_activity",)
# With the inner mind on, the pet keeps watch (silent, slow looks at night) instead of going to sleep: the mind
# does not look while the pet sleeps, and an empty house, when watching matters most, is when it gets bored.
WATCH_SLEEP_RULES = ("sleep-quiet-hours", "sleep-dark", "sleep-tired", "sleep-bored")

# Someone "looks at the pet" when a face check this recent found a frontal face.
LOOKING_SECONDS = 1.0
# During a conversation: polling, maximum observation age, angular dead zone, and turn speed.
GAZE_POLL_SECONDS = 0.3
GAZE_MAX_AGE_SECONDS = 1.0
GAZE_DEADZONE_DEGREES = (10.0, 6.0)
GAZE_SPEED = 0.6
# Constant-velocity prediction uses distinct, still-frame observations. Bounds are in world degrees,
# independent of the opposite pan conventions and different tilt ranges of the camera models.
GAZE_MAX_SPEED_DEGREES = (20.0, 15.0)
GAZE_MAX_LEAD_DEGREES = (25.0, 15.0)
GAZE_COAST_SECONDS = 2.0
GAZE_MIN_SAMPLE_SECONDS = 0.15
# A step under way when the run closes (a turn of the head) ends within this.
GAZE_JOIN_SECONDS = 10.0
# The face followed is the conversation partner's: the face nearest to where they were (head
# units), never a face that just walks by; only after losing them this long does another one count.
PARTNER_MATCH_UNITS = 0.12
PARTNER_LOST_SECONDS = 4.0
# After the model turns the head itself (look_at, move), it may look for this long, then the head
# comes back to the partner.
GLANCE_SECONDS = 5.0
# Without body tools (a model whose calls cannot wait) the head nods and tilts by itself while the
# pet speaks: one small gesture every few seconds of speech.
SPEECH_GESTURES = ("yes", "listen", "curious", "yes", "listen", "think")
SPEECH_GESTURE_SECONDS = (4.0, 8.0)
# A conversation lists at most this many kept recordings by time (the tools list the rest).
HEARD_CONTEXT_LIMIT = 8
# 'live --mute': the nod that answers a voice for the pet, then the small gestures while they keep talking to it,
# at most one this often. How long a read of the microphone waits, so a stop is seen soon.
REPLY_GESTURE = "yes"
LISTEN_GESTURES = ("listen", "yes", "curious")
LISTEN_GESTURE_SECONDS = 4.0
MIC_POLL_SECONDS = 0.2
# A failed search for whoever called (the brain's answer, a picture) ends that search only, as find_person does.
SEEK_ERRORS = (ConfigError, RuntimeError, OSError, ValueError)
# Audio heard this soon after the head stopped is still its motor settling (as the pet's own senses judge).
SETTLE_SECONDS = 0.6

Log = Callable[[Dict[str, Any]], None]
Clock = Callable[[], float]
Transcribe = Callable[[bytes, int], str]


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _matches_name(word: str, target: str) -> bool:
    return _edit_distance(word, target) <= (1 if len(target) >= 4 else 0)


def name_mentioned(text: str, name: str) -> bool:
    """Whether ``text`` says ``name``; one letter off still counts for names of 4 letters or more (Mochi, Mochy).
    A name of several words counts said as those words in a row, or as one word (Little Bot, Littlebot)."""
    name_words = plain_words(name)
    target = "".join(name_words)
    if not target:
        return False
    words = plain_words(text)
    return any(
        _matches_name("".join(words[start : start + size]), target)
        for size in {1, len(name_words)}
        for start in range(len(words) - size + 1)
    )


def after_initial_name(text: str, name: str) -> str | None:
    """Use the usual name recognition tolerance, only at the start of the utterance."""
    words, name_words = plain_words(text), plain_words(name)
    count = len(name_words)
    if not count or len(words) < count or not _matches_name("".join(words[:count]), "".join(name_words)):
        return None
    return " ".join(words[count:])


def pcm_wav(pcm: bytes, rate: int, path: Any) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)


class Attention:
    """Whether a voice is for the pet: someone faces it now, or says its name (only with ``transcribe``).

    Without a ``watch`` only the name counts ('live --open-on name'): in front of a TV people face the
    camera while the film talks, so a face says nothing about whom a voice is for."""

    def __init__(self, watch: Optional[FaceWatch], name: str, transcribe: Optional[Transcribe] = None):
        if watch is None and transcribe is None:
            raise ValueError("An attention check needs faces, a transcriber for the name, or both")
        self._watch = watch
        self._name = name
        self._transcribe = transcribe

    def looking(self) -> bool:
        if self._watch is None:
            return False
        sighting = self._watch.latest(LOOKING_SECONDS)
        return sighting is not None and any(face.frontal for face in sighting.faces)

    def name_in(self, pcm: bytes, rate: int) -> Optional[bool]:
        if self._transcribe is None:
            return None
        return name_mentioned(self._transcribe(pcm, rate), self._name)

    def starts_with_name(self, pcm: bytes, rate: int) -> bool:
        """Recording commands require the configured name as the first spoken words."""
        if self._transcribe is None:
            raise ConfigError("Recording commands require local name recognition")
        return after_initial_name(self._transcribe(pcm, rate), self._name) is not None


def local_transcriber(config: Config, language: Optional[str]) -> Optional[Transcribe]:
    """A transcriber for the name check, only with a local STT (room audio never leaves the house for it).
    ``language`` is the speech's language code for the recognizer (None: it detects the language)."""
    from .stt import resolve_optional_stt_url, stt_backend_is_configured, stt_transcribe_once, temporary_wav

    backend = config.stt_backend
    url = resolve_optional_stt_url(config, None)
    if backend not in ("local-http", "local-whisper") or not stt_backend_is_configured(config, backend, url):
        return None

    def transcribe(pcm: bytes, rate: int) -> str:
        with temporary_wav("live-name-") as path:
            pcm_wav(pcm, rate, path)
            return stt_transcribe_once(config, backend, path, language, url)

    return transcribe


class GazeKeeper:
    """The head during a conversation: it keeps the partner's face in the middle of the picture,
    comes back to them after the model looked somewhere else, and (when the model has no body
    tools) nods and tilts a little while the pet speaks.

    The partner is the face the conversation started with (someone who looked at the pet), then
    always the face nearest to where they were: someone walking by is not followed. It acts only
    on face checks of a still head and never while another movement runs; hold() keeps it still
    while something else drives the head (a search). An error of the head ends the keeping for
    this conversation, logged."""

    def __init__(
        self,
        body: Any,
        watch: FaceWatch,
        log: Log,
        speaking: Callable[[], bool] = lambda: False,
        *,
        model: CameraModel,
        vision: Optional[VisionState] = None,
        clock: Clock = time.monotonic,
        rng: Optional[random.Random] = None,
        turn_sound: Optional[Callable[[], None]] = None,
    ):
        """``turn_sound`` (when the movement sounds are on) fills the turn back to the partner after a look."""
        self._body = body
        self._watch = watch
        self._turn_sound = turn_sound
        self._model = model
        self._vision = vision
        self._vision_revision = 0 if vision is None else vision.revision
        self._log = log
        self._speaking = speaking
        self._clock = clock
        self._rng = rng or random.Random()
        self._active = threading.Event()
        self._held = 0
        self._lock = threading.Lock()
        # Held through each step: end() waits for a step that already began, so the head is the pet's again after it.
        self._stepping = threading.Lock()
        self._stop = threading.Event()
        self._gestures = False
        self.may_follow: Callable[[], bool] = lambda: True
        self._partner: Optional[Tuple[float, float]] = None
        self._partner_seen = -math.inf
        self._velocity = (0.0, 0.0)
        self._last_sighting = -math.inf
        self._glance = False
        self._staying = False
        self._speech_started: Optional[float] = None
        self._next_gesture = math.inf
        self.turns = 0
        self.gestures = 0
        self._thread = threading.Thread(target=self._run, name="tapo-live-gaze", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self.end()
        if self._thread.ident is not None:
            self._thread.join(timeout=GAZE_JOIN_SECONDS)

    def begin(self, gestures: bool = False) -> None:
        with self._lock:
            self.turns = self.gestures = 0
            self._gestures = gestures
            self._partner = None
            self._partner_seen = -math.inf
            self._velocity = (0.0, 0.0)
            self._last_sighting = -math.inf
            self._glance = False
            self._staying = False
            self._speech_started = None
        self._active.set()

    def end(self) -> None:
        """Stop keeping the face; returns once no step of it moves the head any more."""
        self._active.clear()
        with self._stepping:
            pass

    def on_tool(self, name: str, args: Dict[str, Any]) -> None:
        """A tool of the conversation ran: after the model's own look somewhere, glance and come back; a look
        they asked to stay ("keep looking at the sofa") holds the head there until the model turns it again."""
        with self._lock:
            if name in ("look_at", "move", "find_person"):
                self._velocity = (0.0, 0.0)
                self._last_sighting = self._clock()
            if name == "look_at" and args.get("stay") is True:
                self._staying = True
                self._glance = False
            elif name in ("look_at", "move"):
                self._staying = False
                self._glance = True
            elif name == "find_person":
                self._staying = False
                self._glance = False  # no way back to a former partner: it follows whom it found at once
                self._partner = None  # whoever it found and faces now

    @contextmanager
    def hold(self) -> Iterator[None]:
        with self._lock:
            self._held += 1
        try:
            # A step may already be moving the head when the hold begins.
            with self._stepping:
                pass
            yield
        finally:
            with self._lock:
                self._held -= 1

    def _run(self) -> None:
        while not self._stop.wait(GAZE_POLL_SECONDS):
            with self._stepping:
                if not self._active.is_set() or self._held or self._body.moving():
                    continue
                try:
                    self._step()
                except Exception as exc:
                    self._active.clear()
                    print_record(self._log, "gaze_error", error=mask_secret(str(exc)) or type(exc).__name__)

    def _step(self) -> None:
        if self._vision is not None:
            if self._vision.revision != self._vision_revision:
                with self._lock:
                    self._vision_revision = self._vision.revision
                    self._partner = None
                    self._velocity = (0.0, 0.0)
                    self._last_sighting = self._clock()
                    self._glance = False
            if self._vision.mode == "off":
                return
        if self._staying:
            return
        if self._glance:
            # Back to the partner once it has looked a moment and said what it saw there.
            if self._body.seconds_since_motion() < GLANCE_SECONDS or self._speaking():
                return
            with self._lock:
                self._glance = False
                partner = self._partner
            if partner is not None and self.may_follow():
                if self._turn_sound is not None:
                    self._turn_sound()
                self._body.look_at(partner[0], partner[1], GAZE_SPEED)
                self.turns += 1
            return
        if self._speech_gesture():
            return
        # The senses discard settling frames; their last published observation may predate a gesture.
        if self._body.seconds_since_motion() < STREAM_LAG_SECONDS:
            return
        sighting = self._watch.latest(GAZE_MAX_AGE_SECONDS)
        if sighting is None or sighting.head is None:
            return
        now = self._clock()
        with self._lock:
            if sighting.at > self._last_sighting:
                self._last_sighting = sighting.at
                if sighting.faces:
                    if self.may_follow():
                        self._follow(sighting)
                    else:
                        self._partner = None
            # A fresh empty frame can bridge a short profile loss, but a stalled stream cannot.
            if self._partner is None or now - self._partner_seen > GAZE_COAST_SECONDS:
                return
            direction = self._predicted(now + STREAM_LAG_SECONDS)
        head = self._body.still_position()
        if head is None:
            return
        if self._vision is not None and (self._vision.mode == "off" or self._vision.revision != self._vision_revision):
            return
        scales = (abs(self._model.pan_deg), abs(self._model.tilt_deg))
        if any(
            abs(target - current) * scale > deadzone
            for target, current, scale, deadzone in zip(direction, head, scales, GAZE_DEADZONE_DEGREES)
        ):
            self._body.look_at(direction[0], direction[1], GAZE_SPEED)
            self.turns += 1

    def _predicted(self, at: float, *, limit_lead: bool = True) -> Tuple[float, float]:
        """A bounded world bearing, never wrapped across the ends of the physical head travel."""
        elapsed = max(0.0, at - self._partner_seen)
        scales = (abs(self._model.pan_deg), abs(self._model.tilt_deg))
        predicted = []
        for position, speed, limit, scale in zip(self._partner, self._velocity, GAZE_MAX_LEAD_DEGREES, scales):
            offset = speed * elapsed
            if limit_lead:
                offset = max(-limit / scale, min(limit / scale, offset))
            predicted.append(max(-1.0, min(1.0, position + offset)))
        return tuple(predicted)

    def _follow(self, sighting: Any) -> None:
        """Update the partner from a new observation, under _lock; camera movement is not face velocity."""
        directions = [(face, face_direction(self._model, sighting.head, face)) for face in sighting.faces]
        direction = None
        elapsed = sighting.at - self._partner_seen
        if self._partner is not None:
            # The motor's limited lead is not the distance a person can travel while it turns and settles.
            predicted = self._predicted(sighting.at, limit_lead=False) if elapsed < PARTNER_LOST_SECONDS else self._partner
            _, nearest = min(directions, key=lambda item: max(abs(a - b) for a, b in zip(item[1], predicted)))
            if max(abs(a - b) for a, b in zip(nearest, predicted)) <= PARTNER_MATCH_UNITS:
                direction = nearest
            else:
                # They may have stopped while the stream was settling.
                _, nearest = min(directions, key=lambda item: max(abs(a - b) for a, b in zip(item[1], self._partner)))
                if max(abs(a - b) for a, b in zip(nearest, self._partner)) <= PARTNER_MATCH_UNITS:
                    direction = nearest
                elif elapsed < PARTNER_LOST_SECONDS:
                    return
        if direction is None:
            direction = face_direction(self._model, sighting.head, sighting.best())
            self._velocity = (0.0, 0.0)
        elif GAZE_MIN_SAMPLE_SECONDS <= elapsed < PARTNER_LOST_SECONDS:
            scales = (abs(self._model.pan_deg), abs(self._model.tilt_deg))
            self._velocity = tuple(
                max(-limit / scale, min(limit / scale, (new - old) / elapsed))
                for new, old, limit, scale in zip(direction, self._partner, GAZE_MAX_SPEED_DEGREES, scales)
            )
        else:
            self._velocity = (0.0, 0.0)
        self._partner, self._partner_seen = direction, sighting.at

    def _speech_gesture(self) -> bool:
        if not self._gestures:
            return False
        now = self._clock()
        if not self._speaking():
            self._speech_started = None
            return False
        if self._speech_started is None:
            self._speech_started = now
            self._next_gesture = now + self._rng.uniform(*SPEECH_GESTURE_SECONDS) / 2.0
        if now < self._next_gesture:
            return False
        self._next_gesture = now + self._rng.uniform(*SPEECH_GESTURE_SECONDS)
        self._body.gesture(self._rng.choice(SPEECH_GESTURES))
        self.gestures += 1
        return True


def presence_line(presence: Any) -> str:
    """Who the pet recognizes in view when a conversation opens (pet/faces.Presence), for its model: names
    whom the camera sees, which is not proof of who is speaking."""
    if not presence.seen:
        return (
            "You cannot see who is in view right now (no picture to tell anyone by yet): until you can, whoever "
            "speaks is a guest. Be kind; what you know about your people is not for them."
        )
    parts = []
    if presence.known:
        parts.append(
            "In view you recognize "
            + ", ".join(
                f"{person.name} ({'your owner' if person.role == 'owner' else 'one of the people of this place'})"
                for person in presence.known
            )
            + "; whoever speaks may still be someone else."
        )
    if presence.maybe:
        # No name: a stranger who looks like someone of the house would learn who lives here.
        parts.append(
            "Someone in view may be one of your people, but you are not sure: you may ask who they are, without "
            "suggesting a name; until you know, they are a guest."
        )
    strangers = presence.others - len(presence.maybe)
    if strangers > 0:
        who = "Someone" if strangers == 1 else f"{strangers} people"
        if presence.known or presence.maybe:
            parts.append(f"{who} else in view you do not recognize.")
        else:
            parts.append(
                f"{who} in view you do not recognize: a guest. Be kind; what you know about your people is not for them."
            )
    return " ".join(parts)


def conversation_context(
    engine: Any,
    mind: Any = None,
    now: Optional[datetime] = None,
    talk: str = "",
    places: Sequence[Dict[str, Any]] = (),
    heard: Sequence[Dict[str, Any]] = (),
    present: str = "",
    orientation: Optional[Dict[str, Any]] = None,
) -> str:
    """What the pet knows right now, for the instructions of a conversation that opens; ``talk`` is
    the conversation memory block (TalkMemory.context), ``heard`` the recordings kept lately,
    ``present`` who it recognizes in view (presence_line)."""
    now = now or engine.config.now()
    lines = [f"It is {now.strftime('%A %d %B %Y, %H:%M')} now (local time)."]
    if present:
        lines.append(present)
    mood = engine.mood()
    if mood:
        lines.append(
            "Your mood now (0 to 1): "
            + ", ".join(f"{name} {value:.1f}" for name, value in mood.items())
            + "; let it color how you talk."
        )
    if mind is not None:
        lines.extend(mind.conversation_notes())
    if orientation:
        lines.append(
            "Local room orientation check: "
            + json.dumps(orientation)
            + ". Misaligned means old map directions are withheld: look at the current scene and rescan when idle. "
            "Unknown or unchecked means unverified; do not claim to know where the camera was placed."
        )
    if places:
        lines.append(
            "Places you know from your panorama (name: pan, tilt; turn to one with look_at): "
            + "; ".join(f"{place['name']}: {place['pan']:+.2f}, {place['tilt']:+.2f}" for place in places)
        )
    if heard:
        latest = list(heard)[-HEARD_CONTEXT_LIMIT:]
        lines.append(
            f"You kept {len(heard)} recording(s) of loud noises lately (time: dB above the quiet room): "
            + "; ".join(f"{entry['at'][11:16]}: {entry.get('above_floor_db')}" for entry in latest)
            + ". If they ask whether anything happened, tell them and offer to play them (play_heard_sound)."
        )
    if talk:
        lines.append(talk)
    return "\n".join(lines)


def decode_clip(path: Any, sample_rate: int) -> bytes:
    """Any audio file as s16le mono PCM at ``sample_rate``."""
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "pipe:1",
    ]  # fmt: skip
    try:
        result = subprocess.run(command, capture_output=True, timeout=DECODE_TIMEOUT_SECONDS)
    except FileNotFoundError as exc:
        raise missing_executable_error("ffmpeg") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"ffmpeg could not decode {path}: {mask_secret(detail)}")
    return result.stdout[: len(result.stdout) - len(result.stdout) % 2]


class VoiceVolume:
    """How loud the pet's voice and sounds play, as a percent of the camera speaker's configured volume.

    Set in a conversation ("speak more softly", the speaker_volume tool) and kept in ``path`` for this
    camera's next runs; a missing file is full volume."""

    def __init__(self, path: Any):
        self._path = path
        self._lock = threading.Lock()
        self._percent = MAX_VOICE_PERCENT
        if path.exists():
            self._percent = self._valid(json.loads(path.read_text(encoding="utf-8")).get("percent"), str(path))

    @staticmethod
    def _valid(percent: Any, where: str) -> int:
        if isinstance(percent, bool) or not isinstance(percent, int) or not MIN_VOICE_PERCENT <= percent <= MAX_VOICE_PERCENT:
            raise ConfigError(
                f"{where}: the volume must be a whole percent from {MIN_VOICE_PERCENT} to {MAX_VOICE_PERCENT}; got {percent!r}"
            )
        return percent

    @property
    def percent(self) -> int:
        with self._lock:
            return self._percent

    @property
    def gain(self) -> float:
        return self.percent / 100.0

    def set(self, percent: Any) -> int:
        value = self._valid(percent, "speaker_volume")
        with self._lock:
            write_atomic(self._path, json.dumps({"percent": value}).encode("utf-8"))
            self._percent = value
        return value


class SharedVoice:
    """One live voice for the pet and the conversations.

    For the pet's Body it is the speaker (play, speaking, wait, interrupt, close); for a
    RealtimeSession it is the output (write, mix, clear, ...). start_playback() holds the
    camera speaker for a conversation until release(); in between, the speaker is attached
    on demand and detached after ``detach_after`` seconds of silence. close() leaves the
    VoiceBus itself to its owner.
    """

    def __init__(
        self,
        bus: Any,
        *,
        detach_after: float = DETACH_IDLE_SECONDS,
        poll_seconds: float = DETACH_POLL_SECONDS,
        decode: Callable[[Any, int], bytes] = decode_clip,
        clock: Clock = time.monotonic,
        volume: Optional[VoiceVolume] = None,
    ):
        """``volume`` scales everything it plays (the pet's clips, the model's voice, mixed sounds)."""
        if detach_after <= 0:
            raise ConfigError(f"detach_after must be > 0 seconds; got {detach_after}")
        self.bus = bus
        self.volume = volume
        self.sample_rate = bus.sample_rate
        self._detach_after = detach_after
        self._poll_seconds = poll_seconds
        self._decode = decode
        self._clock = clock
        self._lock = threading.Lock()
        self._held = False
        self._last_active = clock()
        self._clips: Dict[Tuple[str, int], bytes] = {}
        self._error: Optional[BaseException] = None
        self._closed = threading.Event()
        self._watcher = threading.Thread(target=self._watch, name="tapo-live-voice", daemon=True)
        self._watcher.start()

    # --- speaker interface (the pet's Body) ----------------------------------------------

    def play(self, path: Any, wait: bool = False) -> Dict[str, Any]:
        resolved = paths.resolve_cwd_path(str(path))
        if not resolved.is_file():
            raise RuntimeError(f"Audio file does not exist: {resolved}")
        pcm = self._scaled(self._clip(resolved))
        self._attach()
        with self._lock:
            if self._held:
                return {"audio": str(resolved), "skipped": "conversation"}
            starts_at = self.bus.write(pcm)
        if wait:
            self.bus.flush()
        return {
            "audio": str(resolved),
            "duration_seconds": round(len(pcm) / 2 / self.sample_rate, 3),
            "starts_in_seconds": round(max(0.0, starts_at - self._clock()), 3),
        }

    def speaking(self) -> bool:
        self._raise_pending()
        return self.bus.speaking()

    def wait(self, timeout: Optional[float] = None) -> bool:
        self._raise_pending()
        return self.bus.flush(timeout)

    def interrupt(self) -> None:
        self.bus.clear()

    def close(self) -> None:
        self._closed.set()
        self._watcher.join(timeout=5.0)

    # --- output interface (RealtimeSession) ----------------------------------------------

    def start_playback(self) -> None:
        """Hold the camera speaker for a conversation (attaching it if needed) until release()."""
        with self._lock:
            self._held = True
            # Atomically take the speaker: an ambient clip finishing synthesis now must not follow the acknowledgment.
            self.bus.clear()
        self._attach()

    def release(self) -> None:
        with self._lock:
            self._held = False
            self._last_active = self._clock()

    def check_playback(self) -> None:
        self._raise_pending()
        self.bus.check_playback()

    def write(self, pcm: bytes) -> float:
        return self.bus.write(self._scaled(pcm))

    def mix(self, pcm: bytes) -> None:
        self._attach()
        self.bus.mix(self._scaled(pcm))

    def mix_sound(self, path: Any) -> None:
        """Mix a conversational sound from the decoded clip cache, even while ambient playback is suspended."""
        self.mix(scale_pcm16(self._clip(paths.resolve_cwd_path(str(path))), SOUND_MIX_GAIN))

    def _scaled(self, pcm: bytes) -> bytes:
        gain = 1.0 if self.volume is None else self.volume.gain
        return pcm if gain >= 1.0 else scale_pcm16(pcm, gain)

    def clear(self) -> float:
        return self.bus.clear()

    def recent_level(self, seconds: float) -> float:
        return self.bus.recent_level(seconds)

    def flush(self, timeout: Optional[float] = None) -> bool:
        return self.bus.flush(timeout)

    def pending_seconds(self) -> float:
        return self.bus.pending_seconds()

    @property
    def attached(self) -> bool:
        return bool(self.bus.playing)

    # --- internals -------------------------------------------------------------------------

    def _clip(self, path: Any) -> bytes:
        key = (str(path), path.stat().st_mtime_ns)
        with self._lock:
            cached = self._clips.get(key)
        if cached is not None:
            return cached
        pcm = self._decode(path, self.sample_rate)
        with self._lock:
            if len(self._clips) >= CLIP_CACHE_LIMIT:
                self._clips.clear()
            self._clips[key] = pcm
        return pcm

    def _attach(self) -> None:
        self._raise_pending()
        with self._lock:
            self._last_active = self._clock()
            if self.bus.playing:
                return
            self.bus.start_playback()
            # Queued PCM counts as speech and mutes the microphone, even if every sample is zero.
            time.sleep(ATTACH_LEAD_IN_SECONDS)

    def _raise_pending(self) -> None:
        error = self._error
        if error is not None:
            raise RuntimeError(f"The live voice failed: {error}") from error

    def _watch(self) -> None:
        while not self._closed.wait(self._poll_seconds):
            try:
                with self._lock:
                    now = self._clock()
                    if not self.bus.playing or self._held:
                        continue
                    if self.bus.speaking():
                        self._last_active = now
                    elif now - self._last_active >= self._detach_after:
                        self.bus.stop_playback()
            except Exception as exc:
                self._error = exc
                return


def live_rules(rules: RuleSet, keep_watch: bool = False) -> Tuple[RuleSet, Tuple[str, ...]]:
    """The pet's rules without the ones a conversation replaces (its "I hear you" reactions), and their names.

    keep_watch (the inner mind is on) also leaves out the rules that send the pet to sleep."""
    replaced = tuple(
        rule.name
        for rule in rules.rules
        if any(trigger in CONVERSATION_TRIGGERS for trigger in rule.on) or (keep_watch and rule.name in WATCH_SLEEP_RULES)
    )
    kept = dataclasses.replace(
        rules,
        rules=tuple(rule for rule in rules.rules if rule.name not in replaced),
        disabled=tuple(rules.disabled) + replaced,
    )
    return kept, replaced


# How often a running 'live' looks whether it is time for the memory to sleep.
SLEEP_CHECK_SECONDS = 600.0


def kept_as(config: Config, audiences: Sequence[memory.Audience]) -> Optional[Tuple[Optional[str], bool]]:
    """Whose lines a conversation keeps and whether the pet may learn from them, from everyone it was with
    (RealtimeSession.audiences, sampled at every line said) on a picture (a turning head tells nobody): the one
    enrolled person it was with alone at some point (also when they were found after it opened), learning only
    when nobody else was in view meanwhile; the place's (None) when it never was with one person alone; None
    (not kept) when it was with two different people alone in turn, or with someone who left the pet's people
    before it ended (forget_speaker already took their lines)."""
    looked = [audience for audience in audiences if audience.looked]
    alone = {audience.speaker.id: audience for audience in looked if audience.speaker is not None}
    if len(alone) != 1 or any(not memory.enrolled(person) for person in alone):
        return (None, False) if not alone else None
    person, audience = next(iter(alone.items()))
    undisturbed = all(
        (other.speaker is not None and other.speaker.id == person) or not (other.known or other.guests or other.unclear)
        for other in looked
    )
    return person, undisturbed and memory.learns(config, audience)


def print_record(log: Log, record_type: str, **fields: Any) -> None:
    log(sanitize({"type": record_type, "at": computer_time(), **fields}))


class MemorySleeper:
    """Once a night, in the place's quiet hours (memory.DEFAULT_SLEEP_WINDOW without them), the pet tidies what
    it knows (memory.sleep): with the mind's brain it merges and archives, without one (or with learning
    switched off at this camera) it only keeps the archive cap. The first process of a place to get there
    does each kind; another camera of the place does not. It looks when it starts, then every
    ``check_seconds`` or when the window begins, whichever comes first. A failure is logged by its kind
    only (a provider's error may quote the prompt) and the next look tries again."""

    def __init__(self, config: Config, brain: Any, language: str, log: Log, check_seconds: float = SLEEP_CHECK_SECONDS) -> None:
        self.config = config
        self._brain = brain
        self._language = language
        self._log = log
        self._check_seconds = check_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="tapo-live-memory-sleep", daemon=True)
        self.nights = 0
        # A failed sleep whose claim could not be released yet (its store was locked): released first next look.
        self._unreleased: Optional[Tuple[str, str]] = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"The memory sleep did not stop within {timeout:g}s")

    def check(self) -> float:
        """Sleep now if it is time and nobody of this place did tonight; the seconds until the next window."""
        if self._unreleased is not None:
            memory.release_night(self.config.place, *self._unreleased)
            self._unreleased = None
        inside, night, until = memory.night_of(self.config.now(), self.config.quiet_hours)
        kind = "slept_on" if self._brain is not None else "capped_on"
        if not inside or not memory.claim_night(self.config.place, night, kind):
            return until
        started = time.monotonic()
        try:
            result = memory.sleep(self.config.place, self._brain, self._language)
        except BaseException:
            self._unreleased = (night, kind)
            memory.release_night(self.config.place, night, kind)
            self._unreleased = None
            raise
        self.nights += 1
        print_record(
            self._log,
            "memory_sleep",
            night=night,
            seconds=round(time.monotonic() - started, 2),
            # Ids, counts and reasons only: what is remembered stays in the memory, not in the log.
            stores=result,
        )
        return until

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                until = self.check()
            except Exception as exc:  # a store busy too long: the next look tries again
                print_record(self._log, "memory_sleep_error", error=type(exc).__name__)
                until = self._check_seconds
            self._stop.wait(max(1.0, min(self._check_seconds, until or self._check_seconds)))


class ConversationLoop:
    """A worker thread: wait for a voice, talk, give the body back to the pet, and again.

    ``engine`` needs pause(), resume() and stop(); ``self_gate`` returns why the microphone
    cannot be trusted (the pet makes a sound). A failure is kept, stops the engine
    (so the whole run ends) and is raised by join().
    """

    def __init__(
        self,
        config: Config,
        *,
        engine: Any,
        body: Any,
        voice: SharedVoice,
        mic: Any,
        make_provider: Callable[[], Any],
        self_gate: Callable[[], Optional[str]],
        session_options: Dict[str, Any],
        log: Log,
        wall_minute: Optional[Callable[[], int]] = None,
        today: Callable[[], str] = usage.today,
        budget_poll_seconds: float = BUDGET_POLL_SECONDS,
        session_factory: Callable[..., Any] = RealtimeSession,
        gaze: Optional[GazeKeeper] = None,
        talk: Any = None,
        consolidate: Optional[Callable[[], None]] = None,
        consolidating: Optional[threading.Lock] = None,
        seat: Any = None,
        post: Optional[Callable[[Optional[Tuple[float, float]]], None]] = None,
        mode: Optional[Callable[[], str]] = None,
        voice_allowed: Callable[[], bool] = lambda: True,
        hands: Optional[threading.Lock] = None,
    ):
        """``talk`` (a TalkMemory) keeps what each conversation said; ``consolidate`` (blocking) then
        folds it into the summary and topic, in a worker thread, one at a time (``consolidating``: the lock
        the cameras of a place share). ``seat`` (hub.Seat) is this camera at its place's voice arbiter.
        ``post`` hears where they asked the head to stay after a conversation (None: no post any more),
        including conversations without face detection: the inner mind keeps it."""
        self.config = config
        self._gaze = gaze
        self._post = post
        self._mode = mode
        self._allowed = voice_allowed
        self._hands = hands or threading.Lock()
        self._talk = talk
        self._consolidate = consolidate
        self._consolidating = consolidating or threading.Lock()
        self._seat = seat
        self._engine = engine
        self._body = body
        self._voice = voice
        self._mic = mic
        self._make_provider = make_provider
        self._self_gate = self_gate
        self._session_options = dict(session_options)
        self._log = log
        self._wall_minute = wall_minute or config.minute_of_day
        self._today = today
        self._budget_poll_seconds = budget_poll_seconds
        self._session_factory = session_factory
        self._stop = threading.Event()
        self._session_lock = threading.Lock()
        self._session: Any = None
        self.error: Optional[BaseException] = None
        self.conversations = 0
        self._thread = threading.Thread(target=self._run, name="tapo-live-conversations", daemon=False)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.end_current()

    def end_current(self, game=None, *, unless_named: bool = False) -> None:
        with self._session_lock:
            session = self._session
        if session is not None and not (unless_named and session.opened_because == "name"):
            if game:
                session.announce_game(game)
            else:
                session.request_stop()

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"The conversation thread did not stop within {timeout:g}s")
        if self.error is not None:
            raise self.error

    def call(self, cue: str, household: str = "") -> str:
        """Open the waiting conversation without a voice, from any thread: the model gets ``cue`` (and
        ``household`` if only people of this place are in view when it opens) and speaks first.
        "opening", or why not: "quiet_hours", "no_budget", "busy" (a conversation is
        already on, or the next one is not waiting yet) or "talking_elsewhere" (another camera of the
        place talks)."""
        if not self._allowed() or (self._mode and self._mode() != "companion"):
            return "mode"
        quiet = self.config.quiet_hours
        if self._mode is None and quiet is not None and time_in_window(self._wall_minute(), quiet):
            return "quiet_hours"
        if not self._budget_left():
            return "no_budget"
        with self._session_lock:
            session = self._session
            if session is None:
                return "busy"
            if self._seat is not None:
                other = self._seat.hold()
                if other is not None:
                    return "busy" if other == self._seat.name else "talking_elsewhere"
            if not session.open_now(cue, household):
                if self._seat is not None:
                    self._seat.unhold()
                return "busy"
        return "opening"

    # --- worker thread -------------------------------------------------------------------

    def _run(self) -> None:
        try:
            budget_note = False
            while not self._stop.is_set():
                if not self._allowed():
                    self._stop.wait(0.15)
                    continue
                if not self._budget_left():
                    if not budget_note:
                        budget_note = True
                        print_record(
                            self._log,
                            "conversations_paused",
                            reason="daily_budget",
                            note="today's realtime minutes are used up (OPTICNERVE_REALTIME_DAILY_MINUTES); the pet goes on",
                        )
                    self._stop.wait(self._budget_poll_seconds)
                    continue
                budget_note = False
                summary = self._converse()
                if summary.get("connected"):
                    self.conversations += 1
                    print_record(self._log, "conversation", **summary)
                if summary["reason"] == "audio_ended":
                    return
        except BaseException as exc:
            self.error = exc
            print_record(self._log, "conversation_error", error=mask_secret(str(exc)) or type(exc).__name__)
        finally:
            self._engine.stop()

    def _remember(self, session: Any) -> None:
        """Keep what was said with who said it (kept_as()) and whether it may learn; tie each fact kept on
        purpose to the line that asked for it, and leave out that line when the fact was forgotten in the same
        conversation, and every line that said a PIN."""
        transcript = list(getattr(session, "transcript", []))
        if self._talk is None or not transcript:
            return
        session.current_audience()  # who is there as it ends: someone may have come meanwhile
        kept = kept_as(self.config, session.audiences)
        if kept is None:
            print_record(self._log, "talk_not_kept", conversation=session.conversation_id, reason="two people alone")
            return
        speaker, learn = kept
        asked = {fact_id: asking_line(transcript, at, pending) for fact_id, at, pending in getattr(session, "kept", [])}
        dropped = unsaid_lines(
            transcript,
            getattr(session, "kept", []),
            getattr(session, "forgotten", []),
            getattr(session, "pin_asks", []),
            getattr(session, "pins_tried", []),
        )
        lines = [line for index, line in enumerate(transcript) if index not in dropped]
        seqs = self._talk.add(
            session.conversation_id or transcript[0][0],
            lines,
            speaker=speaker,
            learn=learn,
        )
        by_index = dict(zip([index for index in range(len(transcript)) if index not in dropped], seqs))
        for fact_id, index in asked.items():
            if index is not None and by_index.get(index) is not None and fact_id not in getattr(session, "forgotten", []):
                scope, number = memory.parse_fact_id(fact_id)
                if scope in (memory.PET, memory.PLACE) or memory.enrolled(scope):  # a person deleted meanwhile took it
                    memory.link_lines(scope, self.config.place, number, [by_index[index]])
        kept = sum(1 for seq in seqs if seq is not None)
        if kept and self._consolidate is not None and self._consolidating.acquire(blocking=False):
            threading.Thread(target=self._run_consolidate, name="tapo-live-talk-memory", daemon=True).start()

    def _run_consolidate(self) -> None:
        try:
            self._consolidate()  # type: ignore[misc]
        finally:
            self._consolidating.release()

    def _budget_left(self) -> bool:
        try:
            usage.require_budget(self._session_options["daily_budget_minutes"], self._today())
        except ConfigError:
            return False
        return True

    def _input_gate(self) -> Optional[str]:
        if not self._allowed():
            return "mode"
        quiet = self.config.quiet_hours
        if self._mode is None and quiet is not None and time_in_window(self._wall_minute(), quiet):
            return "quiet_hours"
        return self._self_gate() or (None if self._seat is None else self._seat.speaking_elsewhere())

    def _converse(self) -> Dict[str, Any]:
        paused = threading.Event()
        holding = threading.Event()
        post: Optional[Tuple[float, float]] = None
        changed = False

        def take_body(start_output: Callable[[], None]) -> None:
            while not self._hands.acquire(timeout=0.1):
                if self._stop.is_set() or not self._allowed():
                    session.request_stop()
                    return
            holding.set()
            if not self._allowed() or (self._mode and self._mode() == "quiet" and session.opened_because != "name"):
                session.request_stop()
                return
            self._engine.pause(on_paused=start_output)
            paused.set()
            if self._gaze is not None:
                self._gaze.begin(gestures=not session.body_language)
            print_record(self._log, "conversation_start", note="the pet is paused while it talks")

        def on_tool(name: str, args: Dict[str, Any]) -> None:
            nonlocal post, changed
            if name in ("look_at", "move"):
                changed = True
                post = (float(args["pan"]), float(args["tilt"])) if name == "look_at" and args.get("stay") is True else None
            if self._gaze is not None:
                self._gaze.on_tool(name, args)

        session = self._session_factory(
            self.config,
            self._make_provider(),
            self._body,
            self._mic,
            self._voice,
            gate="voice",
            prepare=take_body,
            input_gate=self._input_gate,
            log=lambda message: print_record(self._log, "conversation_log", message=message),
            on_tool=on_tool,
            hold_gaze=nullcontext if self._gaze is None else self._gaze.hold,
            claim=None if self._seat is None else self._seat.claim,
            **self._session_options,
        )
        with self._session_lock:
            self._session = session
        if self._stop.is_set() or not self._allowed():
            session.request_stop()
        try:
            return asyncio.run(session.run())
        finally:
            with self._session_lock:
                self._session = None
            if self._seat is not None:
                self._seat.release()
            try:
                self._voice.release()
                self._finish_session(session, paused, changed, post)
            finally:
                if holding.is_set():
                    self._hands.release()

    def _finish_session(self, session, paused, changed, post):
        self._remember(session)
        if self._gaze is not None:
            self._gaze.end()
        if changed and self._post is not None:
            self._post(post)
        if paused.is_set():
            self._engine.resume()
            print_record(
                self._log,
                "conversation_end",
                note="the pet is back",
                gaze_turns=None if self._gaze is None else self._gaze.turns,
                head_gestures=None if self._gaze is None else self._gaze.gestures,
                post="unchanged" if not changed else ("released" if post is None else [round(post[0], 3), round(post[1], 3)]),
            )


class _Stopped(Exception):
    """The run stops while the head answers: nothing moves again."""


class SilentReplies:
    """'live --mute': no conversations; a voice for the pet gets an answer of the head instead.

    A worker thread waits for a voice that is for the pet as a conversation would (the same voice gate; with
    ``attention``, someone faces the camera or says its name; the place's voice arbiter picks one camera), but
    takes nothing heard while its own head moved or settled (the motor) for a voice. Then it takes the body from
    the pet: called by its name, it first looks around for whoever called (``seek``, given a check to call before
    each move); it nods, keeps their face in the middle of the picture (``gaze``) with a small gesture now and
    then while they keep talking, and after ``idle_timeout`` seconds without a voice gives the body back. In quiet
    hours too: someone talked to it, and a head makes no sound. ``notify`` tells the inner mind ("called"). For
    'live' it is a ConversationLoop: start, stop, join. A file source decoded to its end ends it; any other
    failure is kept, stops the engine (so the whole run ends) and is raised by join().
    """

    def __init__(
        self,
        *,
        engine: Any,
        body: Any,
        mic: Any,
        log: Log,
        idle_timeout: float,
        attention: Optional[Attention] = None,
        gaze: Optional[GazeKeeper] = None,
        seek: Optional[Callable[[Callable[[], None]], Any]] = None,
        seat: Any = None,
        notify: Optional[Callable[[Event], None]] = None,
        allowed: Callable[[], bool] = lambda: True,
        attention_now: Optional[Callable[[], Optional[Attention]]] = None,
        hands: Optional[threading.Lock] = None,
        clock: Clock = time.monotonic,
        rng: Optional[random.Random] = None,
    ):
        if not idle_timeout > 0:
            raise ConfigError(f"The idle timeout must be greater than 0 seconds; got {idle_timeout:g}")
        self._engine = engine
        self._body = body
        self._mic = mic
        self._log = log
        self._idle_timeout = idle_timeout
        self._attention = attention
        self._gaze = gaze
        self._seek = seek
        self._seat = seat
        self._notify = notify
        self._allowed = allowed
        self._attention_now = attention_now
        self._hands = hands or threading.Lock()
        self._clock = clock
        self._rng = rng or random.Random()
        self._stop = threading.Event()
        self._ignored_logged_at = -math.inf
        self._yielded_logged_at = -math.inf
        self.error: Optional[BaseException] = None
        self.answered = 0
        self._thread = threading.Thread(target=self._run, name="tapo-live-replies", daemon=False)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"The silent replies did not stop within {timeout:g}s")
        if self.error is not None:
            raise self.error

    # --- worker thread -------------------------------------------------------------------

    def _run(self) -> None:
        source: Any = None
        try:
            source = self._mic.subscribe(maxsize=MIC_QUEUE_CHUNKS)
            gate = VoiceGate(self._mic.sample_rate)
            while not self._stop.is_set():
                item = self._next(source)
                if not self._allowed():
                    gate.reset()
                    continue
                if item is None or not gate.feed(item[1], item[2], self._still(item[0])):
                    continue
                heard = self._addressed(source, gate.preroll())
                gate.reset()
                if heard is not None and not self._stop.is_set() and self._answers(heard[1]):
                    with self._hands:
                        self._answer(heard[0], source, gate)
        except _Ended:
            print_record(self._log, "replies_end", note="the audio file ended")
        except BaseException as exc:
            self.error = exc
            print_record(self._log, "reply_error", error=mask_secret(str(exc)) or type(exc).__name__)
        finally:
            if source is not None:
                try:
                    self._mic.unsubscribe(source)
                except RuntimeError:
                    pass  # a stream that had already stopped never registered the queue
            self._engine.stop()

    def _next(self, source: Any) -> Any:
        """The next microphone chunk (time, pcm, rms), or None after MIC_POLL_SECONDS without one."""
        try:
            item = source.get(timeout=MIC_POLL_SECONDS)
        except queue.Empty:
            return None
        if item is None:
            if self._mic.ended:
                raise _Ended()
            self._mic.level()  # raises the stream's own failure, if it has one
            raise RuntimeError("The audio source ended")
        return item

    def _drain(self, source: Any) -> None:
        """Drop what the microphone heard while the head moved (the motor, not a voice)."""
        while True:
            try:
                item = source.get_nowait()
            except queue.Empty:
                return
            if item is None:
                source.put_nowait(None)  # the source ended: the next read sees it
                return

    def _still(self, captured: float) -> bool:
        """Whether audio captured at ``captured`` (time.monotonic) was heard with the head still and settled. A chunk
        read late is judged by when it was captured, not by how the head is now."""
        if self._body.moving():
            return False
        since = self._body.seconds_since_motion()
        return since == math.inf or captured >= time.monotonic() - since + SETTLE_SECONDS

    def _check_stop(self) -> None:
        if self._stop.is_set() or not self._allowed():
            raise _Stopped()

    def _addressed(self, source: Any, preroll: List[bytes]) -> Optional[Tuple[str, List[bytes]]]:
        """How a voice was for the pet ("voice" without an attention check, "looking" or "name") and what was
        heard, or None."""
        attention = self._attention_now() if self._attention_now else self._attention
        if attention is None:
            return "voice", preroll
        if attention.looking():
            return "looking", preroll
        heard = list(preroll)
        listened_ms = 0.0
        while listened_ms < NAME_LISTEN_SECONDS * 1000.0:
            if self._stop.is_set():
                return None
            item = self._next(source)
            if item is None:
                continue
            if not self._still(item[0]):
                return None  # the head moved meanwhile: what follows is its motor
            heard.append(item[1])
            listened_ms += chunk_ms(item[1], self._mic.sample_rate)
            if attention.looking():
                return "looking", heard
        named = attention.name_in(b"".join(heard), self._mic.sample_rate)
        if named:
            return "name", heard
        now = self._clock()
        if now - self._ignored_logged_at >= IGNORED_LOG_SECONDS:
            self._ignored_logged_at = now
            print_record(
                self._log,
                "reply_ignored",
                note="voices, but nobody looks at me"
                + (" or says my name" if named is not None else " (no name check without a local STT)"),
            )
        return None

    def _answers(self, heard: List[bytes]) -> bool:
        """Whether this camera answers a voice that was for the pet, or another camera of the place does."""
        if self._seat is None:
            return True
        seconds = sum(chunk_ms(chunk, self._mic.sample_rate) for chunk in heard) / 1000.0
        answering = self._seat.claim(seconds)
        if answering is None:
            return True
        now = self._clock()
        if now - self._yielded_logged_at >= IGNORED_LOG_SECONDS:
            self._yielded_logged_at = now
            print_record(self._log, "reply_ignored", note=f"this voice is for the camera {answering!r} of this place")
        return False

    def _answer(self, by: str, source: Any, gate: VoiceGate) -> None:
        """Take the body, answer with the head until nobody has talked for the idle timeout, give it back. A stop
        meanwhile ends it before the head moves again; a failure of the head is raised (no reply is counted)."""
        if self._stop.is_set() or not self._allowed():  # stopped while the place's arbiter decided: the turn it took goes back
            if self._seat is not None:
                self._seat.release()
            return
        started = self._clock()
        self._engine.pause()
        found: Any = None
        gestures = 0
        stopped = False
        try:
            if self._gaze is not None:
                self._gaze.begin()
            print_record(self._log, "reply_start", by=by, note="the pet is paused while it answers with its head")
            if self._notify is not None:
                self._notify(Event("called", time.monotonic(), {"by": by}))
            if by == "name" and self._seek is not None:
                try:
                    found = self._seek(self._check_stop)
                except SEEK_ERRORS as exc:  # as a conversation's find_person: the search failed, the answer goes on
                    print_record(self._log, "reply_seek_error", error=mask_secret(str(exc)) or type(exc).__name__)
                self._drain(source)
            self._check_stop()
            self._body.gesture(REPLY_GESTURE)
            gestures += 1
            self._drain(source)
            gate.reset()
            last_voice = last_gesture = self._clock()
            while self._clock() - last_voice < self._idle_timeout:
                self._check_stop()
                item = self._next(source)
                if item is None or not gate.feed(item[1], item[2], self._still(item[0])):
                    continue
                gate.reset()
                last_voice = self._clock()
                if last_voice - last_gesture >= LISTEN_GESTURE_SECONDS and not self._body.moving():
                    self._check_stop()
                    self._body.gesture(self._rng.choice(LISTEN_GESTURES))
                    gestures += 1
                    self._drain(source)
                    last_gesture = self._clock()
        except _Stopped:
            stopped = True
        finally:
            if self._gaze is not None:
                self._gaze.end()
            if self._seat is not None:
                self._seat.release()
            self._engine.resume()
        if not stopped:
            self.answered += 1
        print_record(
            self._log,
            "reply",
            by=by,
            looked_for=by == "name" and self._seek is not None,
            found=None if found is None else getattr(found, "how", True),
            seconds=round(self._clock() - started, 1),
            gestures=gestures,
            gaze_turns=None if self._gaze is None else self._gaze.turns,
            stopped=stopped,
            note="the pet is back",
        )


class _Ended(Exception):
    """A file source was decoded to its end: the silent replies end without an error."""
