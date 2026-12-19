"""One realtime conversation: gate, half duplex, barge-in, tools, timers and the daily budget.

  gate         nothing is paid until the gate opens: "always" connects at once, "voice"
               waits for the pet's local voice-activity detector and sends the last
               PREROLL_SECONDS first so the first words are not lost, "manual" waits for Enter;
               open_now(cue) opens a waiting gate without a voice and the model speaks first
  half duplex  the camera speaker sits next to its microphone, so while the pet's voice can
               still be heard (out.speaking(): queued audio plus a tail sized by probe-echo)
               the model gets silence instead of the microphone and never hears itself; a microphone
               that already removes the pet's voice (``echo_cancelled``: a phone in communication mode)
               reaches the model throughout, so the model's own speech detection lets people interrupt
  barge-in     if the microphone stays well above the expected echo for BARGE_IN_MS while
               the pet speaks, its voice is cut (out.clear()), the provider response is
               cancelled and the muted microphone audio is sent, so the model hears the user
  timers       idle timeout (no voice from either side) and a session limit of
               min(max_minutes, minutes left today); usage is charged every checkpoint, which
               also ends the session once today's total (other sessions included) reaches the
               daily budget, and checks that the camera still plays the live voice
  tools        run in worker threads: movements one at a time with at most one more queued
               (further ones are refused), the rest beside them; look takes at most
               LOOK_LIMIT pictures per LOOK_WINDOW_SECONDS. A body action is answered as soon
               as it is checked (its sound already mixed) and its head movement runs after the
               answer, because live models hold their next words until a call is answered

Everything deterministic (VAD, gates, timers, budget, tool limits) lives here; the model
only talks and calls tools. The voice output starts playing on the camera only when the
gate opens, so the speaker stays free while the session waits.
"""

from __future__ import annotations

import asyncio
import json
import math
import queue
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from functools import partial
from typing import Any, Awaitable, Callable, ContextManager, Deque, Dict, List, Optional, Sequence, Set, Tuple

from .. import memory, paths, pin, pinpad
from ..companion.recording_voice import RecordingPhrase, RecordingState, stable_recording
from ..config import Config
from ..errors import ConfigError
from ..media import snapshot
from ..memory import Audience
from ..personas import active_persona, pet_name
from ..pet.senses import AudioSense, AudioSettings
from ..pinpad import PinPad
from ..probes import EchoCalibration
from . import RealtimeEvent, RealtimeProvider, ToolSpec, VisionState, require_proactive_video
from . import budget as usage
from .audio import DEFAULT_VOICE_TAIL_SECONDS
from .continuity import (
    CONTINUATION_INSTRUCTIONS,
    HISTORY_TOOL,
    RENEW_AHEAD_SECONDS,
    RENEW_QUIET_SECONDS,
    RENEW_TIMEOUT_SECONDS,
    recent_history,
)
from .tools import (
    GESTURE_TOOLS,
    HEAD_TOOLS,
    LOOK_TOOLS,
    MOTION_TOOLS,
    TOOL_ERRORS,
    VIEW_MOVES,
    VISION_TOOLS,
    WEB_SEARCH_GUIDANCE,
    MoveSounds,
    Picture,
    PinNeeded,
    Searcher,
    Seeker,
    ToolOutcome,
    ToolRunner,
    build_instructions,
    build_tools,
    scale_pcm16,
)

GATES = ("always", "voice", "manual")
ROLES = ("user", "assistant")
PREROLL_SECONDS = 1.5
VAD_MIN_RMS = 0.006
VAD_NOISE_RATIO = 3.0
NOISE_ADAPT = 0.05
BARGE_IN_MS = 300.0
BARGE_IN_MARGIN = 3.0
BARGE_IN_MIN_RMS = 0.02
# Without probe-echo, assume the echo is as loud as the voice: barge-in then needs a clearly louder user.
DEFAULT_ECHO_GAIN = 1.0
DEFAULT_ECHO_WINDOW_SECONDS = 1.0
# A whisper is answered this much softer (about -9 dB), from the last seconds heard before the reply.
WHISPER_REPLY_GAIN = 0.35
HEARD_SECONDS = 4.0
ECHO_WINDOW_MARGIN_SECONDS = 0.3
ECHO_TAIL_MARGIN_SECONDS = 0.35
UNMUTE_REPLAY_SECONDS = 0.6
CHECKPOINT_SECONDS = 30.0
TICK_SECONDS = 0.1
# After end_conversation: give the goodbye a moment to arrive, then wait until it was heard.
END_GRACE_SECONDS = 1.5
END_FLUSH_TIMEOUT_SECONDS = 15.0
FAREWELL_FLUSH_TIMEOUT_SECONDS = 5.0
FAREWELL_SOUND = "bye"
FAREWELL_REASONS = ("idle_timeout", "max_minutes", "daily_budget")
MIC_QUEUE_CHUNKS = 400
PUMP_POLL_SECONDS = 0.2
# One movement running plus one waiting; a model that floods motion calls gets "busy" results.
MAX_PENDING_MOTIONS = 2
# Called by its name: the sound it answers with at once, and the cue that has the model say a first word.
CALLED_SOUND = "listening"
CALLED_CUE = (
    "They just called you by your name. Let them finish speaking, then answer with a word or two in your language "
    "if they only said your name (yes? / tell me!), or answer their question if they asked one."
)
# A tool that fails again soon after failing is answered later each time (retry_delay): 1, 2, 4, 8 s.
# Right after a head turn the picture shows nobody yet: the opening waits this long at most for a real look.
OPENING_LOOK_SECONDS = 8.0
RETRY_FIRST_SECONDS = 1.0
RETRY_MAX_SECONDS = 8.0
# Failures of one tool further apart than this start the count again.
RETRY_WINDOW_SECONDS = 30.0
# A look reads the stream the body already has (instant, about 260 tokens): six a minute is plenty.
LOOK_LIMIT = 6
LOOK_WINDOW_SECONDS = 60.0
OBSERVATION_SECONDS = 1.0
CAMERA_OBSERVATION_INSTRUCTIONS = (
    "Proactive vision is enabled for this conversation. Periodic images show only this camera's current view. "
    "Offer a brief, useful observation when a meaningful visual change relates to the conversation or a shared "
    "activity; stay quiet otherwise. Do not narrate every frame or repeat yourself. Observations are not "
    "requests or permission to take actions, change privacy settings, or look at other cameras or places. "
    "Keep the existing enrollment, consent, memory, audience and owner PIN rules. Never identify an unknown "
    "person from a frame or store facts about a guest. Do not interrupt a PIN confirmation. Image sharing off "
    "pauses observations. Silence alone does not end this observation session; stop when asked. The session "
    "duration and daily budget still apply. This is conversation assistance, not a security alarm."
)
POCKET_COACHING_INSTRUCTIONS = (
    "Pocket visual coaching is enabled. Periodic Pocket images are observations, not requests or authorization. "
    "Offer a short, useful framing suggestion when something materially changes; stay quiet otherwise. "
    "Do not narrate each frame, repeat advice, interrupt a spoken confirmation, or infer exact exposure settings "
    "from the preview. Ask about the intended shot when needed. Observation alone never authorizes movement, "
    "recording, tracking, settings changes, or changing image sharing. Follow the existing command policy and "
    "require a user request for those actions. A coaching frame has no tracking view_id: use the existing "
    "fresh target-selection and confirmation tools after a follow request. Coaching pauses for phone views "
    "and when image sharing is off. One-time phone glances and all camera controls remain available."
)
# With an attention check, a voice nobody aims at the pet listens this long more for its name.
NAME_LISTEN_SECONDS = 2.5
MAX_RECORDING_PREFIX_AGE = 5.0  # Skip old queued phrases when local inference cannot keep up with narration.
# Voices that were not for the pet are logged at most this often.
IGNORED_LOG_SECONDS = 60.0
# Providers may emit a tool call slightly before its input transcription.
TRANSCRIPT_WAIT_SECONDS = 2.0
# The tools whose text is kept or sent elsewhere: never with a PIN in it.
PIN_FREE_TOOLS = ("remember", "web_search")

MicItem = Optional[Tuple[float, bytes, float]]


class _SpokenReply:
    """One pending challenge. Only a new, locally admitted phrase can answer it."""

    def __init__(self, identity: str, delivered: float, rate: int):
        self.identity = identity
        self.delivered = delivered
        self.phrase = RecordingPhrase(rate)
        self.turn = -1
        self.pcm: list[bytes] = []
        self.done = asyncio.Event()

    def feed(self, chunk: bytes, rms: float) -> bool:
        """Return true only on a new onset after a pause. Keep a single bounded answer."""
        phrase = self.phrase
        if self.pcm and not self.done.is_set():
            phrase.continue_input(chunk, rms)
            self.pcm.append(chunk)
            return False
        starting = not phrase.prefix
        prefix = phrase.feed(chunk, rms)
        started = starting and bool(prefix or phrase.prefix)
        if started:
            self.pcm = []
            self.done.clear()
        if prefix:
            self.pcm = prefix
        return started

    def finish_if_quiet(self) -> None:
        if self.pcm and not self.done.is_set() and self.phrase.ended:
            quiet = self.phrase.quiet_samples >= self.phrase.pause_seconds * self.phrase.rate
            if not quiet:
                self.pcm = []  # A time-limited fragment cannot confirm a command.
            self.done.set()
            self._reset_phrase(quiet)

    def discard_partial(self) -> None:
        """Do not splice a free answer across a recording boundary."""
        if self.turn >= 0 and not self.done.is_set():
            self.turn = -1
            self.pcm.clear()
            self.done.set()
            self._reset_phrase(False)

    def _reset_phrase(self, ready: bool) -> None:
        floor = self.phrase.sense.floor
        self.phrase = RecordingPhrase(self.phrase.rate)
        self.phrase.sense.floor = floor
        self.phrase.ready = ready


def asking_line(transcript: Sequence[Tuple[str, str, str]], at: int, pending: bool) -> Optional[int]:
    """The index of the line that asked to keep a fact: the next one of the person if their words were still
    being transcribed when the tool ran, else their last one before it."""
    users = [index for index, (_, role, _) in enumerate(transcript) if role == "user"]
    if pending:
        return next((index for index in users if index >= at), None)
    return next((index for index in reversed(users) if index < at), None)


def unsaid_lines(
    lines: Sequence[Tuple[str, str, str]],
    kept: Sequence[Tuple[str, int, bool]] = (),
    forgotten: Sequence[str] = (),
    pin_asks: Sequence[Tuple[int, bool]] = (),
    pins_tried: Sequence[str] = (),
) -> Set[int]:
    """The lines of a conversation kept nowhere (its memory, another camera it moves to): the line that asked to
    keep a fact forgotten in it, and every line that said a PIN, right or wrong (the owner's words at each
    verify_pin, and any line that says one of the PINs tried)."""
    asked = {fact_id: asking_line(lines, at, pending) for fact_id, at, pending in kept}
    dropped = {asked[fact_id] for fact_id in forgotten if asked.get(fact_id) is not None}
    dropped |= {index for at, pending in pin_asks if (index := asking_line(lines, at, pending)) is not None}
    dropped |= {index for index, (_, _, text) in enumerate(lines) if pin.mentions(text, pins_tried)}
    return dropped


def voice_tail_seconds(echo: Optional[EchoCalibration]) -> float:
    """How long after the last sample was sent the pet's own voice may still reach the microphone."""
    return DEFAULT_VOICE_TAIL_SECONDS if echo is None else echo.latency_seconds + ECHO_TAIL_MARGIN_SECONDS


def retry_delay(failures: int, first: float, cap: float) -> float:
    """How long the answer to the n-th failure in a row of one tool waits: first, then doubling up to cap. A model
    that calls a tool again the moment it failed then cannot fire a burst of calls (and of excuses)."""
    if failures < 1:
        raise ValueError(f"failures counts from 1; got {failures}")
    return min(cap, first * 2 ** (failures - 1))


def motion_kind(name: str) -> str:
    """'gesture' for a motion that only shows a feeling, 'directed' for one that turns the head somewhere."""
    return "gesture" if name in GESTURE_TOOLS else "directed"


def chunk_ms(chunk: bytes, rate: int) -> float:
    return len(chunk) / 2 / rate * 1000.0


class EnergyVad:
    """Voice when a chunk is above an absolute floor and well above the adaptive noise floor."""

    def __init__(self, min_rms: float = VAD_MIN_RMS, ratio: float = VAD_NOISE_RATIO, noise_rms: Optional[float] = None):
        self.min_rms = min_rms
        self.ratio = ratio
        self.noise = noise_rms

    def threshold(self) -> float:
        return max(self.min_rms, (self.noise or 0.0) * self.ratio)

    def voiced(self, rms: float) -> bool:
        if self.noise is None:
            self.noise = rms
        voice = rms > self.threshold()
        if not voice:
            self.noise += NOISE_ADAPT * (rms - self.noise)
        return voice


class VoiceGate:
    """Open on the same sustained, syllabic speech the pet hears. Keep trusted audio for the first words."""

    def __init__(self, rate: int, noise_rms: Optional[float] = None, speech_activity: Any = None):
        self.rate = rate
        self.speech_activity = speech_activity
        self.sense = AudioSense(AudioSettings(voice_abs=VAD_MIN_RMS), noise_floor=noise_rms)
        self._samples = 0
        self._preroll: Deque[bytes] = deque()
        self._preroll_ms = 0.0

    def feed(self, chunk: bytes, rms: float, trusted: bool = True) -> bool:
        self._samples += len(chunk) // 2  # RTSP can deliver several chunks at once.
        if not trusted:
            self.reset()
            return False
        self._preroll.append(chunk)
        self._preroll_ms += chunk_ms(chunk, self.rate)
        while self._preroll_ms - chunk_ms(self._preroll[0], self.rate) >= PREROLL_SECONDS * 1000.0:
            self._preroll_ms -= chunk_ms(self._preroll.popleft(), self.rate)
        if self.speech_activity is not None:
            return self.speech_activity.feed(chunk) == "start"
        events = self.sense.process(self._samples / self.rate, rms)
        return any(event.kind == "voice_activity" for event in events)

    def preroll(self) -> List[bytes]:
        return list(self._preroll)

    def reset(self) -> None:
        """Forget the voice so far (it was not for the pet): the gate opens again only on new voice."""
        self.sense.reset_voice()
        if self.speech_activity is not None:
            self.speech_activity.reset()
        self._preroll.clear()
        self._preroll_ms = 0.0


def last_seconds(chunks: List[bytes], rate: int, seconds: float) -> List[bytes]:
    """The latest chunks that together last at most ``seconds``."""
    kept: List[bytes] = []
    total_ms = 0.0
    for chunk in reversed(chunks):
        total_ms += chunk_ms(chunk, rate)
        if total_ms > seconds * 1000.0:
            break
        kept.append(chunk)
    return kept[::-1]


class HalfDuplex:
    """Per microphone chunk: "pass" it, "mute" it (the pet is speaking) or "barge" in."""

    def __init__(self, echo_gain: float, barge_in: bool = True):
        self.echo_gain = echo_gain
        self.barge_in = barge_in
        self._loud_ms = 0.0

    def barge_threshold(self, output_level: float) -> float:
        return max(BARGE_IN_MIN_RMS, self.echo_gain * output_level * BARGE_IN_MARGIN)

    def decide(self, rms: float, duration_ms: float, speaking: bool, output_level: float) -> str:
        if not speaking:
            self._loud_ms = 0.0
            return "pass"
        if self.barge_in and rms > self.barge_threshold(output_level):
            self._loud_ms += duration_ms
        else:
            self._loud_ms = 0.0
        if self._loud_ms >= BARGE_IN_MS:
            self._loud_ms = 0.0
            return "barge"
        return "mute"


class MicPump:
    """Moves AudioStream chunks from its thread-safe subscriber queue onto an asyncio queue."""

    def __init__(self, mic: Any, loop: asyncio.AbstractEventLoop, target: "asyncio.Queue[MicItem]"):
        self.mic = mic
        self._loop = loop
        self._target = target
        self._source: "queue.Queue[MicItem]" = mic.subscribe(maxsize=MIC_QUEUE_CHUNKS)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="tapo-realtime-mic", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self.mic.unsubscribe(self._source)
        except RuntimeError:
            pass  # a stream that had already stopped never registered the queue

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._source.get(timeout=PUMP_POLL_SECONDS)
            except queue.Empty:
                continue
            try:
                self._loop.call_soon_threadsafe(self._target.put_nowait, item)
            except RuntimeError:
                return  # the event loop is closed
            if item is None:
                return


async def wait_for_enter() -> None:
    """Resolve when Enter is pressed (a daemon thread reads stdin, so Ctrl-C never hangs on it)."""
    loop = asyncio.get_running_loop()
    done: "asyncio.Future[str]" = loop.create_future()

    def read() -> None:
        line = sys.stdin.readline()
        loop.call_soon_threadsafe(lambda: done.done() or done.set_result(line))

    threading.Thread(target=read, name="tapo-realtime-enter", daemon=True).start()
    if not await done:
        raise RuntimeError("stdin is closed: --gate manual needs an interactive terminal")


def _log_stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class RealtimeSession:
    """Runs one conversation; run() returns a summary once it ended (or raises what ended it)."""

    def __init__(
        self,
        config: Config,
        provider: RealtimeProvider,
        body: Any,
        mic: Any,
        out: Any,
        *,
        vision: Optional[VisionState] = None,
        max_minutes: float = 10.0,
        idle_timeout: float = 60.0,
        daily_budget_minutes: float = 60.0,
        gate: str = "voice",
        barge_in: bool = True,
        local_activity: bool = False,
        echo: Optional[EchoCalibration] = None,
        echo_cancelled: bool = False,
        video_source: Optional[str] = None,
        dry_run_body: bool = False,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], str] = usage.today,
        log: Callable[[str], None] = _log_stderr,
        enter_waiter: Callable[[], Awaitable[None]] = wait_for_enter,
        snapshot_fn: Callable[..., Any] = snapshot,
        prepare: Optional[Callable[[Callable[[], None]], None]] = None,
        input_gate: Optional[Callable[[], Optional[str]]] = None,
        seeker: Optional[Seeker] = None,
        picture: Optional[Picture] = None,
        attention: Optional[Any] = None,
        name_only: bool = False,
        attention_now: Optional[Callable[[], Any]] = None,
        play_game: Optional[Callable[..., Any]] = None,
        close_eyes: Optional[Callable[[str], None]] = None,
        context: Optional[Callable[[Audience], str]] = None,
        audience: Optional[Callable[[], Audience]] = None,
        on_tool: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        hold_gaze: Callable[[], ContextManager[None]] = nullcontext,
        searcher: Optional[Searcher] = None,
        voice_style: Optional[Callable[[bytes, int], Any]] = None,
        heard: Any = None,
        history: Optional[Callable[[Audience], Sequence[Tuple[str, str]]]] = None,
        claim: Optional[Callable[[float], Optional[str]]] = None,
        mosaic: Optional[Picture] = None,
        rooms: Sequence[str] = (),
        elsewhere: Any = None,
        carry_on: Optional[Callable[["RealtimeSession"], str]] = None,
        pin_pad: Optional[Callable[..., Any]] = None,
        move_sounds: Optional[MoveSounds] = None,
        volume: Any = None,
        companion: Any = None,
        proactive_vision: bool = False,
        recording: RecordingState | None = None,
        recording_standby: Optional[Callable[[], Awaitable[None]]] = None,
        next_provider: Optional[Callable[[], RealtimeProvider]] = None,
    ):
        """``prepare`` (blocking) runs when the gate opens: it calls the supplied playback starter once it has
        canceled ambient behavior, before waiting for the motor to finish. ``hold_gaze`` keeps automatic
        tracking still during a directed turn, its capture, and the on_tool notification. ``input_gate``
        returns why the microphone cannot be trusted right now (the pet makes a sound);
        such audio never opens the voice gate. ``seeker`` (with vision on-demand) gives the model
        find_person, which turns the head until it faces whoever talks. ``picture`` takes the pictures
        of look instead of a camera snapshot. ``attention`` decides whether a voice is for the pet:
        looking() says someone faces the camera now, name_in(pcm, rate) whether they said its name
        (None when it cannot tell); a voice opens the gate only when one of them says yes. ``name_only``: only
        the pet's name opens it (a TV may be on), and the instructions say most of what it hears is not for it.
        ``audience``
        (blocking) tells who the conversation is with when the gate opens (memory.Audience; nobody recognized
        without it): it decides what the memory block and tools may read and keep. ``context`` (blocking) adds
        what the pet knows right now for that audience to the instructions when the gate opens. ``on_tool``
        hears the name and arguments of every tool that ran well (the live gaze glances and comes back after
        look_at, or stays with look_at stay).
        ``searcher`` gives the model web_search when the provider has no search of its own. ``voice_style``
        (pet/hearing.voice_style) tells a whisper from the last seconds the person spoke: the reply then
        plays softly. ``heard`` (pet/hearing.SoundClips) gives the model the kept recordings of loud noises.
        ``history`` (blocking) gives the lines of earlier conversations as real turns, for a provider that
        seeds_history (read with ``context``, when the gate opens). ``claim`` (blocking; hub.Seat.claim) asks the
        other cameras of the place, once a voice is for the pet: given how many seconds of it were heard, None
        when this camera answers, else the camera that has it (answers it, or played it).
        ``mosaic`` (hub.PlaceHub.mosaic) gives the model look_everywhere: what every camera of the place sees,
        whose other ``rooms`` its instructions name; ``elsewhere`` (places.Elsewhere) gives it look_at_place, the
        other places. ``carry_on`` (blocking; hub.Seat.carry_on) is asked when the conversation opens, once its
        audience is known: the conversation another camera of the place had with them moves here, and what it
        gives (what was said there) joins the instructions. ``pin_pad`` makes the PIN keypad (pinpad.PinPad, its
        default when this computer can show one): with an owner's PIN, the model may open it (pin_pad) so the
        owner types the PIN instead of saying it. ``echo_cancelled``: the microphone never hears the pet's voice
        (a phone's communication audio removes it), so it reaches the model while the pet speaks."""
        if history is not None and not provider.seeds_history:
            raise ConfigError(f"{provider.name} takes no seeded conversation history")
        if gate not in GATES:
            raise ConfigError(f"Unknown gate: {gate}. Use one of: {', '.join(GATES)}")
        self.vision = vision or VisionState()
        if self.vision.mode != "off" and not provider.supports_images:
            raise ConfigError(f"The {provider.name} realtime model does not accept images")
        if proactive_vision:
            require_proactive_video(provider)
        self.proactive_vision = proactive_vision
        self._visual_reply_pending = False
        self._interaction_active = False
        if not math.isfinite(max_minutes) or not max_minutes > 0:
            raise ConfigError(f"The session limit must be greater than 0 minutes; got {max_minutes:g}")
        if not idle_timeout > 0:
            raise ConfigError(f"The idle timeout must be greater than 0 seconds; got {idle_timeout:g}")
        usage.validate_limit(daily_budget_minutes)
        if mic.sample_rate != provider.input_rate:
            raise ValueError(f"The microphone runs at {mic.sample_rate} Hz but {provider.name} expects {provider.input_rate} Hz")
        if out.sample_rate != provider.output_rate:
            raise ValueError(f"The voice output runs at {out.sample_rate} Hz but {provider.name} sends {provider.output_rate} Hz")
        self.config = config
        self.companion = companion
        self._recording = recording
        if not config.share_images and (self.vision.mode != "off" or proactive_vision):
            raise ConfigError("Image sharing is disabled (OPTICNERVE_SHARE_IMAGES=false)")
        if proactive_vision:
            provider.proactive_video = self._wants_live_video(provider)
        self._recording_standby = recording_standby
        self._next_provider = next_provider
        self._previous_seconds = 0.0
        self._standby_since = 0.0
        self._record_phrase: RecordingPhrase | None = None
        self._record_generation = 0
        self._record_reply_done = False
        self._awaiting_post_rec_speech = False
        self._record_result_at = 0.0
        self._record_result_generation: int | None = None
        if recording is not None and (gate != "voice" or attention is None or recording_standby is None or next_provider is None):
            raise ConfigError("Recording standby needs a local voice gate, a standby notification, and a new voice provider")
        self._continuous = getattr(provider, "continuous", False)
        if self._continuous and not barge_in:
            raise ConfigError("--no-barge-in is unavailable for Gemini Live Duplex 1 because the model controls interruptions")
        if companion is not None:
            companion.notify = None if self._continuous else self._companion_note
        self.provider = provider
        self._provider_lock = asyncio.Lock()
        self._provider_ready = asyncio.Event()
        self._provider_ready.set()
        self._provider_drained = asyncio.Event()
        self._rotation: asyncio.Task[None] | None = None
        self._renewing = False
        self._provider_connected = False
        self._provider_closed = False
        self._audio_catchup = False
        self._renewed_at = -math.inf
        self._fresh_voice_required = False
        self._fresh_voice_heard = False
        self._prior_history: List[Tuple[str, str]] = []
        self._carried_context = ""
        self._segment_usage: Dict[str, float] = {}
        self._completed_calls: Dict[str, Tuple[str, dict, bool]] = {}
        self._active_calls: Set[str] = set()
        self.body = body
        self.mic = mic
        self.out = out
        self.max_minutes = max_minutes
        self.idle_timeout = idle_timeout
        self.daily_budget_minutes = daily_budget_minutes
        self.gate = gate
        self.echo = echo
        self.pet_name = pet_name(config, active_persona(config))
        self._clock = clock
        self._today = today
        self._log = log
        self._enter_waiter = enter_waiter
        self._prepare = prepare
        self._input_gate = input_gate
        self._attention = attention
        self.name_only = name_only
        self._attention_now = attention_now
        self._play_game = play_game
        self._close_eyes = close_eyes
        self._context = context
        self._audience = audience
        self._history = history
        self._claim = claim
        self._carry_on = carry_on
        # The room of the camera this conversation moved to (hand_off()).
        self.handed_to = ""
        # The voice that opened the conversation (asked again for the pet's name: called_by_name()).
        self._opening_audio: List[bytes] = []
        # Who the conversation is with: when the gate opens, then whenever a tool or its end asks again
        # (current_audience()); ``audiences``: each one it was with, in order. And its id (the minute it opened
        # and a few random letters: two conversations of one camera can open within a minute).
        self.audience = Audience(config.place, config.camera_profile)
        self.audiences: List[Audience] = []
        self.conversation_id = ""
        # Facts kept on purpose in this conversation: (fact id, lines in the transcript when it was asked,
        # whether the request was still being transcribed), so they are tied to the line that asked; and
        # the ids of the facts forgotten in it.
        self.kept: List[Tuple[str, int, bool]] = []
        self.forgotten: List[str] = []
        # The owner's PIN (pin.py): where each one was asked for or checked (as kept: the owner's words then are
        # kept nowhere, unsaid_lines), the digits of every PIN tried, the speech turn of the last check (one try each
        # time a PIN is said), and from which line on the owner's next words answer a request for it (not logged).
        self.pin_asks: List[Tuple[int, bool]] = []
        self.pins_tried: List[str] = []
        self._pin_turn: Optional[int] = None
        self._pin_answer_at: Optional[int] = None
        self._pin_waiting_for_voice = False
        self._unverified_pin = False
        self._unidentified_pin_turn: int | None = None
        self._pin_set = False
        self._on_tool = on_tool
        self._hold_gaze = hold_gaze
        self.body_language = provider.body_language
        # What was said, in order, for the conversation memory: (ISO minute where the camera is, with its UTC
        # offset; "user" or "assistant"; text).
        self.transcript: List[Tuple[str, str, str]] = []
        self.opened_because = ""
        self._ignored_logged_at = -math.inf
        self._yielded_logged_at = -math.inf
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_requested = False
        self._find_person = seeker is not None and provider.supports_images
        # The PIN keypad, when this computer can show it, and the one open now.
        self._pin_pad_factory = pin_pad if pin_pad is not None else (PinPad if pinpad.available() else None)
        self._pin_pad: Any = None
        self._runner = ToolRunner(
            config,
            body,
            out,
            vision=self.vision,
            video_source=video_source,
            dry_run=dry_run_body,
            snapshot_fn=snapshot_fn,
            seeker=seeker if self._find_person else None,
            picture=picture,
            searcher=None if provider.web_search else searcher,
            heard=heard,
            mosaic=mosaic if provider.supports_images else None,
            elsewhere=elsewhere if elsewhere is not None and elsewhere.places and provider.supports_images else None,
            keypad=self._pin_pad_factory is not None,
            move_sounds=move_sounds,
            volume=volume,
            stopped=lambda: self._ended.is_set(),
            companion=companion,
        )
        # live.VoiceVolume (the voice's own volume, which the output applies), for speaker_volume.
        self._volume = volume
        self._rooms = tuple(rooms) if mosaic is not None and provider.supports_images else ()
        self._places = dict(elsewhere.places) if self._runner._elsewhere is not None else {}
        self._heard_tools = heard is not None
        self._voice_style = voice_style
        # The last seconds of microphone audio while the pet is silent: what the next reply answers.
        self._heard_audio: Deque[bytes] = deque()
        self._heard_ms = 0.0
        self._reply_gain = 1.0
        self._web_search_tool = searcher is not None and not provider.web_search
        self._duplex = HalfDuplex(echo.echo_gain if echo else DEFAULT_ECHO_GAIN, barge_in)
        if echo_cancelled and (echo is not None or local_activity):
            raise ConfigError("An echo-cancelled microphone needs no echo calibration or local speech activity")
        self._echo_cancelled = echo_cancelled
        self._local_activity = local_activity
        self._speech_activity = None
        self._local_speech = None
        self._barge_in_enabled = barge_in
        self._speech_preroll: Deque[bytes] = deque(maxlen=50)
        self._mic_queue_max_age = 0.0
        if local_activity:
            from .processing import SUPPORTED_RATES, SpeechActivity

            if provider.name == "gemini" and mic.sample_rate == 16000:
                # Duplex uses the same local opening gate, then listens continuously.
                if self._continuous:
                    self._local_speech = SpeechActivity(mic.sample_rate)
                else:
                    self._speech_activity = SpeechActivity(mic.sample_rate)
                    provider.manual_activity = True
                    provider.activity_interrupts = barge_in
            elif provider.name == "openai-live" and mic.sample_rate in SUPPORTED_RATES:
                # GPT-Live is full-duplex with server-side turn taking: local VAD opens the gate and
                # detects speech/barge-in on the echo-cancelled stream without manual activity signals.
                self._local_speech = SpeechActivity(mic.sample_rate)
            else:
                raise ConfigError("Local speech activity requires Gemini at 16 kHz or OpenAI GPT-Live at 8/16/24 kHz")
        self._vad = EnergyVad(noise_rms=echo.noise_rms if echo else None)
        self._echo_window = echo.latency_seconds + ECHO_WINDOW_MARGIN_SECONDS if echo else DEFAULT_ECHO_WINDOW_SECONDS
        self._motion_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tapo-realtime-motion")
        self._io_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tapo-realtime-io")
        # Proactive observations wait for a still picture (up to 20 s): never in the way of the tools.
        self._observe_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tapo-realtime-observe")
        # Who is in view as someone speaks: looked at at once, never behind a slow tool (a web search).
        self._audience_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tapo-realtime-audience")
        self._chunks: "asyncio.Queue[MicItem]" = asyncio.Queue()
        self._muted: Deque[bytes] = deque()
        self._muted_ms = 0.0
        self._ended = asyncio.Event()
        self._open_requested = asyncio.Event()
        self._opening: Optional[str] = None
        self._opening_household = ""
        self.waiting = False
        # A voice being judged at the gate (is it for the pet, and for this camera?) and the pet's own opening
        # (open_now, from another thread) exclude each other: the model never gets both.
        self._gate_lock = threading.Lock()
        self._deciding = False
        self._end_reason = ""
        self._failure: Optional[BaseException] = None
        self._ending_since: Optional[float] = None
        self._barged = False
        self._phrase_voiced_ms = 0.0
        self._local_barge_ms = 0.0
        self._current_turn = ""
        self._cancelled_turns: Set[str] = set()
        self._tool_tasks: Set["asyncio.Task[None]"] = set()
        # Motions running or waiting, per kind: a look someone asked for never waits behind a flood of gestures.
        self._motions_pending = {"gesture": 0, "directed": 0}
        # Head tools handed to the motion worker that have not started yet: another one runs before them.
        self._heads_queued = 0
        self._heads_lock = threading.Lock()
        self._runner.moves_waiting = self._head_waiting
        # Per tool: failures in a row and when the last one was (retry_delay).
        self._failures: Dict[str, Tuple[int, float]] = {}
        self._looks: Deque[float] = deque()
        self._looks_lock = threading.Lock()
        self._runner.take_picture_slot = self._take_picture_slot
        self._tool_specs: Dict[str, Any] = {}
        self._transcripts: Dict[str, str] = {"user": "", "assistant": ""}
        self._captions: dict[str, tuple[str, str]] = {}
        self._reply: _SpokenReply | None = None
        self._local_turn = 0
        self._delegated_source: tuple[RealtimeProvider, int] | None = None
        self._quiet_ms = 0.0
        # Held while words being transcribed become a line, so said() (another camera's thread) never reads
        # them twice, as words and as that line.
        self._lines_lock = threading.Lock()
        self._speech_turn = 0
        self._audio_speech_turn: Optional[int] = None
        self._skipped_speech_turn: Optional[int] = None
        self._speech_update = asyncio.Event()
        self._image_lock = asyncio.Lock()
        self._connected_at: Optional[float] = None
        self._charged_until = 0.0
        self._last_activity = 0.0
        self._day = ""
        self.stats: Dict[str, Any] = {
            "turns": 0,
            "images_sent": 0,
            "proactive_images_sent": 0,
            "barge_ins": 0,
            "interruptions": 0,
            "tool_calls": [],
            "audio_out_seconds": 0.0,
            "resumed": 0,
            "renewed": 0,
            "whispered_replies": 0,
            "errors": [],
            "usage": {"events": 0, "last": None, "sum": {}},
        }

    # --- lifecycle ---------------------------------------------------------------------

    def request_stop(self) -> None:
        """End the session from any thread (Ctrl-C of 'live'), even before run(); at the gate nothing connects."""
        self._stop_requested = True
        self._call_soon(self._finish, "stopped")

    def announce_game(self, game: str) -> None:
        """Let an open conversation announce a panel game and drain its voice before handing over."""

        def announce():
            if self._continuous:
                self._log(f"[realtime] handing over to the panel game: {game}. The game plays its own introduction.")
                self.request_stop()
            elif self._provider_connected:
                self._tell_now(f"[Someone started {game} on the home panel. Tell them the game is starting now.]")
                self._ending_since = self._clock()
            else:
                self.request_stop()

        self._call_soon(announce)

    def hand_off(self, to: str) -> None:
        """The conversation moved to the camera of the room ``to`` (from any thread): it ends here at once,
        without a goodbye, and the pet's voice here stops."""
        self.handed_to = to
        self._call_soon(self._handed_off)

    def _handed_off(self) -> None:
        self.out.clear()
        self._finish("handed_off")

    def said(self) -> List[Tuple[str, str, str]]:
        """What was said so far (from any thread), for the camera this conversation moves to: the lines, then the
        words still being transcribed; without the lines kept nowhere (unsaid_lines, as the conversation memory
        leaves them out, live.ConversationLoop._remember)."""
        now = self.config.now().isoformat(timespec="minutes")
        with self._lines_lock:
            pending = [(now, role, " ".join(self._transcripts.get(role, "").split())) for role in ROLES]
            # Words still being transcribed when a tool ran are the next line: its asking line, when it asked.
            lines = list(self.transcript) + [line for line in pending if line[2]]
        dropped = unsaid_lines(lines, list(self.kept), list(self.forgotten), list(self.pin_asks), list(self.pins_tried))
        return [line for index, line in enumerate(lines) if index not in dropped]

    def called_by_name(self) -> bool:
        """Whether the voice that opened this conversation said the pet's name (blocking: asked again with the
        local STT when it opened because someone looked, which comes first)."""
        if self.opened_because == "name":
            return True
        if self.opened_because != "looking" or self._attention is None or not self._opening_audio:
            return False
        return bool(self._attention.name_in(b"".join(self._opening_audio), self.mic.sample_rate))

    def _call_soon(self, callback: Callable[..., None], *args: Any) -> None:
        """Run ``callback`` on the session's loop from another thread; nothing once run() returned and its loop
        closed (the session ended meanwhile: there is nothing left to end)."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            if not loop.is_closed():
                raise

    def open_now(self, cue: str, household: str = "") -> bool:
        """Open the voice gate from any thread without a voice: once connected the model gets ``cue``
        as a written turn and speaks first, with ``household`` after it only when everyone the conversation
        opens with is someone of this place (the night). False when the session is not waiting at the gate."""
        loop = self._loop
        with self._gate_lock:
            if loop is None or not self.waiting or self._deciding or self._opening is not None or self._stop_requested:
                return False
            self._opening, self._opening_household = cue, household
        self._call_soon(self._open_requested.set)
        return True

    async def run(self) -> Dict[str, Any]:
        # The loop is published before the flag is read, so a request_stop() racing with this line is never lost.
        self._loop = asyncio.get_running_loop()
        if self._stop_requested:
            self._finish("stopped")
        # Checked before waiting at the gate (fail fast) and again when it opens, maybe hours later.
        usage.require_budget(self.daily_budget_minutes, self._today())
        if self.gate == "manual":
            self._log("[realtime] press Enter to start talking (Ctrl-C to quit)")
            await self._enter_waiter()
            if self.mic.ended:
                raise RuntimeError("The audio source ended before Enter was pressed")
        self._chunks = asyncio.Queue()
        pump = MicPump(self.mic, asyncio.get_running_loop(), self._chunks)
        pump.start()
        try:
            continuing = False
            while not self._ended.is_set():
                preroll = await self._wait_for_voice() if self.gate == "voice" else []
                if self._ended.is_set():
                    break
                self._opening_audio = preroll
                await self._run_paid_segment(preroll, continuing)
                if self._ended.is_set():
                    break
                # Only the REC timer (or a REC start before connect) returns without ending this conversation.
                await self._close_provider()
                if self._connected_at is not None:
                    self._previous_seconds += self._charged_until - self._connected_at
                    self._connected_at = None
                    continuing = True
                if self._ended.is_set():
                    break
                if self.remaining_minutes <= 0:
                    self._finish("max_minutes")
                    break
                self._standby_since = self._clock()
                if self._reply is not None:
                    self._reply.discard_partial()
                self._audio_catchup = False
                await self._recording_standby()
                if self._ended.is_set():
                    break
                self.provider = self._next_provider()
                self._provider_closed = False
                self._interaction_active = False
                self._current_turn = ""
                self._cancelled_turns.clear()
                self._completed_calls.clear()
                self._segment_usage = {}
                self._visual_reply_pending = False
                self._barged = False
                self._local_barge_ms = 0.0
                if self._local_speech is not None:
                    self._local_speech.reset()
                if self._speech_activity is not None:
                    self._speech_activity.reset()
                    self._speech_preroll.clear()
                self._record_phrase = None
                self._record_reply_done = False
                self._record_result_at = 0.0
                self._record_result_generation = None
        finally:
            self._ended.set()
            stop_selection = self.companion is not None and self.companion.close()
            self._close_pin_pad()
            # A search on the motion worker may still be finishing a turn of the head.
            self.vision.invalidate_captures()
            pump.stop()
            self._motion_executor.shutdown(wait=False, cancel_futures=True)
            self._io_executor.shutdown(wait=False, cancel_futures=True)
            self._observe_executor.shutdown(wait=False, cancel_futures=True)
            self._audience_executor.shutdown(wait=False, cancel_futures=True)
            try:
                if stop_selection:
                    await asyncio.to_thread(self.companion.camera.stop)
            finally:
                await self._close_provider()
        # A conversation that moved to another camera ended there, not here.
        if self._end_reason in FAREWELL_REASONS and not self.handed_to:
            await self._farewell()
        return self.summary()

    @property
    def remaining_minutes(self) -> float:
        """Available voice time at the start of the next provider connection."""
        return max(0.0, self.max_minutes - self._previous_seconds / 60)

    def _wants_live_video(self, provider: RealtimeProvider) -> bool:
        if not self.proactive_vision or not self.config.share_images or self._recording_active():
            return False
        if getattr(provider, "send_video_frame", None) is not None and getattr(provider, "renewable", False):
            return self.vision.mode == "on-demand" and (
                self.companion is None or self.companion.views.default()["source"] == "pocket"
            )
        return True

    async def _close_aborted(self, provider: RealtimeProvider) -> None:
        final = await provider.close()
        if final is None:
            final = getattr(provider, "cumulative_usage", None)
        if final:
            self._final_usage(final)
        self._segment_usage = {}
        self._provider_closed = True

    def _unauthorized_recording(self, *, continuing: bool) -> bool:
        """Whether REC is active without an initial opening cue or an admitted named phrase for this recording."""
        if not self._recording_active():
            return False
        if not continuing and self._opening is not None:
            return False
        return self._record_phrase is None or self._record_generation != self._recording.generation

    async def _await_connect_or_recording(self, connecting: "asyncio.Task[None]", *, abort: Callable[[], bool]) -> bool:
        """Wait for ``connecting`` unless ``abort()`` triggers on a REC transition. Returns True when connected."""
        if self._recording is None:
            await connecting
            return not abort()
        while not connecting.done():
            if abort():
                connecting.cancel()
                await asyncio.gather(connecting, return_exceptions=True)
                return False
            waiter = asyncio.create_task(self._recording.changed.wait())
            try:
                await asyncio.wait((connecting, waiter), return_when=asyncio.FIRST_COMPLETED)
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
        await connecting
        return not abort()

    async def _run_paid_segment(self, preroll: list[bytes], continuing: bool) -> None:
        if self._unauthorized_recording(continuing=continuing):
            return
        self._day = self._today()
        if usage.minutes_used(self._day) >= self.daily_budget_minutes:
            # Another camera of the place used today's last minutes while this one waited: not a failure.
            self._log("[realtime] today's realtime minutes ran out while waiting; not connecting")
            self._finish("daily_budget")
            return
        remaining = usage.require_budget(self.daily_budget_minutes, self._day)
        limit_minutes = min(self.remaining_minutes, remaining)
        tools, instructions = self._catalog(continuing=continuing or self._recording_active())
        self._log(f"[realtime] connecting to {self.provider.name} ({self.provider.model})...")
        # Prepare local playback immediately: recognition/context and the provider must not delay the name acknowledgment.
        prepared = asyncio.get_running_loop().run_in_executor(None, self._take_output)
        connecting = connect_wait = None
        try:
            # Read when the conversation opens (maybe hours after run() began): where the head points now.
            if continuing:
                house = await asyncio.to_thread(self._continuation_state)
                house = CONTINUATION_INSTRUCTIONS + "\n\n" + house
                history = recent_history(self._history_lines())
            else:
                house, history = await asyncio.to_thread(self._opening_context)
                self._prior_history = history
            if self._ended.is_set() or self._unauthorized_recording(continuing=continuing):
                return  # stopped or REC restarted while gathering context: nothing connects
            if self._continuous and not continuing and self._opening is not None:
                household = self._opening_household if self.audience.only_household else ""
                instructions += "\n\nSpeak first when this conversation opens. " + self._opening + household
            if self.proactive_vision:
                self.provider.proactive_video = self._wants_live_video(self.provider)
            connecting = asyncio.create_task(self.provider.connect(instructions + "\n\n" + house, tools, history))
            connect_wait = asyncio.create_task(
                self._await_connect_or_recording(connecting, abort=lambda: self._unauthorized_recording(continuing=continuing))
            )
            _, connected = await asyncio.gather(asyncio.shield(prepared), connect_wait)
            if not connected or self._ended.is_set():
                await self._close_aborted(self.provider)
                return
        finally:
            # A failed speaker must not leave a paid connection opening in the background.
            # The blocking body handoff must also finish before its owner releases it.
            if connect_wait is not None and not connect_wait.done():
                connect_wait.cancel()
            if connecting is not None and not connecting.done():
                connecting.cancel()
            await asyncio.gather(
                prepared,
                *([connect_wait] if connect_wait is not None else []),
                *([connecting] if connecting is not None else []),
                return_exceptions=True,
            )
        if self._ended.is_set() or self._unauthorized_recording(continuing=continuing):
            await self._close_aborted(self.provider)
            return
        self._connected_at = self._charged_until = self._last_activity = self._clock()
        self._provider_connected = True
        if self.companion is not None and self.companion.audio_routes is not None and self.provider.context_updates:
            from ..companion.audio_routes import audio_context

            await self.provider.send_context(audio_context(self.companion.audio_routes))
        usage.charge(self._day, 0.0, new_session=True)
        if not continuing:
            memory.count("conversation")
        self._log(f"[realtime] connected; limit {limit_minutes:.1f} min, idle timeout {self.idle_timeout:g} s")
        if self._recording_active() and self._record_phrase is None:
            preroll = []
        if self._continuous:
            self._fresh_voice_required = bool(continuing or history or self._carried_context)
            self._fresh_voice_heard = False
            if preroll and (self._record_phrase is not None or not self._awaiting_post_rec_speech):
                self._start_voice(preroll)
        elif continuing:
            # The local recognizer has already verified fresh microphone speech for a REC request.
            self._fresh_voice_required = self._record_phrase is None and self._awaiting_post_rec_speech
            self._fresh_voice_heard = not self._fresh_voice_required
        if self.provider.opening_audio_seconds is not None and self._record_phrase is None:
            preroll = last_seconds(preroll, self.mic.sample_rate, self.provider.opening_audio_seconds)
        for chunk in preroll:
            if self._speech_activity is not None:
                await self._send_speech(chunk)
            else:
                if self._local_speech is not None:
                    self._local_speech.feed(chunk)
                await self.provider.send_audio(chunk, self.mic.sample_rate)
        if self._record_phrase is not None:
            self._audio_catchup = True
        if self._opening is not None and not continuing:
            self._log("[realtime] the pet opens the conversation itself")
            if not preroll:
                self._drop_waiting_audio()
            # It sees whom it greets before its first words.
            await self._first_look()
            # Who it opens with now, not who was there when the mind asked: someone may have come or gone.
            if not self._continuous:
                household = self._opening_household if self.audience.only_household else ""
                await self.provider.send_text(self._opening + household)
        elif self.gate == "voice" and self.vision.mode == "on-demand" and not continuing and not self._recording_active():
            # Someone spoke: a first picture of who it is, while the model already listens. Called by
            # name without a face in view, it first turns to find them.
            find = self._find_person and self.opened_because == "name"
            self._start_background(self._first_look(find=find))
        await self._converse(limit_minutes * 60.0, remaining < self.remaining_minutes)

    async def _resume_provider(self) -> None:
        if self._continuous:
            # A paused microphone write can hold _provider_lock. Resume independently of it.
            self._provider_ready.clear()
            paused = self._clock()
        try:
            await self.provider.resume()
        finally:
            if self._continuous:
                # Exclude only the transport gap. Authorization and idle clocks keep running.
                gap = self._clock() - paused
                self._connected_at += gap
                self._charged_until += gap
                self._provider_ready.set()
        self._audio_catchup = True
        self.stats["resumed"] += 1

    async def _close_provider(self) -> None:
        if self._provider_closed:
            return
        self._provider_closed = True
        connected, self._provider_connected = self._provider_connected, False
        final_usage = None
        try:
            self.stats["images_sent"] -= self.provider.discard_pending_images()
            if self._rotation is not None:
                try:
                    await self._rotation
                    self._rotation = None
                except BaseException:
                    # Release the transport without replacing the failed rotation's cause.
                    with suppress(Exception):
                        await self.provider.close()
                    raise
            if connected and self._continuous:
                final_usage = await self.provider.close(rotate=self._resume_provider)
            else:
                final_usage = await self.provider.close()
            if connected:
                # Providers may deliver final text and usage during close.
                async for event in self.provider.events():
                    if event.kind in ("transcript_start", "transcript", "transcript_stop", "turn_complete", "usage"):
                        await self._on_event(event)
        finally:
            # A failed close can still carry final counters. Do not drain a failed stream.
            if final_usage is None:
                final_usage = getattr(self.provider, "cumulative_usage", None)
            if final_usage:
                self._final_usage(final_usage)
            if self._connected_at is not None:
                self._flush_transcripts()
                self._checkpoint(self._clock())

    def summary(self) -> Dict[str, Any]:
        seconds = self._previous_seconds + ((self._charged_until - self._connected_at) if self._connected_at is not None else 0.0)
        return {
            "provider": self.provider.name,
            "model": self.provider.model,
            "gate": self.gate,
            "opened_by": "pet" if self._opening is not None else self.gate,
            "opened_because": self.opened_because or None,
            "handed_to": self.handed_to or None,
            "vision": self.vision.mode,
            "proactive_vision": self.proactive_vision,
            "reason": self._end_reason,
            "connected": self._previous_seconds > 0 or self._connected_at is not None,
            "seconds": round(seconds, 1),
            "minutes_today": round(usage.minutes_used(self._day), 2) if self._day else 0.0,
            "daily_budget_minutes": self.daily_budget_minutes,
            "echo_calibrated": self.echo is not None,
            "local_activity": self._local_activity,
            "mic_queue_max_age_seconds": round(self._mic_queue_max_age, 3),
            **self.stats,
            "audio_out_seconds": round(self.stats["audio_out_seconds"], 1),
        }

    async def _first_look(self, find: bool = False) -> None:
        """One picture when the conversation opens (vision on-demand), counted like a look call; with
        ``find`` the head first turns to whoever talks (find_person) and the model gets their picture."""
        revision = self.vision.revision
        view_route = self._route_revision()
        rec_generation = self._recording.generation if self._recording is not None else None
        if not self.vision.allows(revision) or self._pin_blocking_video():
            return
        loop = asyncio.get_running_loop()
        if find:
            with self._heads_lock:
                self._heads_queued += 1
            outcome = await loop.run_in_executor(self._motion_executor, self._run_head_tool, "find_person", {}, revision)
            if not self.vision.allows(revision) or self._pin_blocking_video():
                return
            self._log(
                "[realtime] turned to find who called: "
                + (
                    f"facing them at pan {outcome.result.get('pan')}, tilt {outcome.result.get('tilt')} ({self._search_note()})"
                    if outcome.result.get("found")
                    else "nobody in sight"
                )
            )
            if outcome.image is not None:
                await self._send_picture(
                    outcome.image,
                    revision,
                    outcome.image_context,
                    await_reply=False,
                    rec_generation=rec_generation,
                    view_route=view_route,
                )
                return
        if not self._take_picture_slot():
            return
        outcome = await loop.run_in_executor(self._io_executor, self._runner.run, "look", {}, revision)
        if outcome.image is None:
            self._log(f"[realtime] the first picture failed: {outcome.result.get('error')}")
            return
        await self._send_picture(
            outcome.image,
            revision,
            outcome.image_context,
            await_reply=False,
            rec_generation=rec_generation,
            view_route=view_route,
        )

    def _view_revision(self) -> int | None:
        return self.companion.view_revision() if self.companion is not None else None

    def _route_revision(self) -> int | None:
        return self.companion.views.revision() if self.companion is not None else None

    async def _check_frame(self, name: str, result: dict, revision: int, view: int | None) -> None:
        if name in ("look_everywhere", "look_at_place"):
            try:
                await asyncio.to_thread(self._runner.require_other_camera_access, name)
            except PinNeeded as exc:
                # The previous authorization expired. Only a fresh request can open a new PIN challenge.
                raise ConfigError("The owner's PIN changed. No picture was sent. Request a fresh look.") from exc
        elif name == "camera_tracking_view":
            self.companion.require_tracking_view(result["view_id"], result["target"])
        if not self.config.share_images or not self.vision.allows(revision) or view != self._view_revision():
            raise ConfigError("The camera view changed during tool delivery. No image was sent.")

    @staticmethod
    def _missed_picture(name: str, outcome: ToolOutcome, error: str = "") -> ToolOutcome:
        if name in VIEW_MOVES or name == "look_at":
            field = "new_view" if name in VIEW_MOVES else "image"
            return ToolOutcome({**outcome.result, field: "not seen: image sharing or the camera view changed during capture"})
        return ToolOutcome({"ok": False, "error": error or "Image sharing or the camera view changed. No picture was sent."})

    async def _send_picture(
        self,
        image: bytes,
        revision: int,
        context: str = "",
        *,
        await_reply: bool = True,
        observation: int | None = None,
        rec_generation: int | None = None,
        view_route: int | None = None,
        tool: tuple[str, dict] | None = None,
    ) -> bool:
        view = self._view_revision()

        def allowed() -> bool:
            if (
                not self.config.share_images
                or not self.vision.allows(revision)
                or view != self._view_revision()
                or (view_route is not None and view_route != self._route_revision())
            ):
                return False
            if not await_reply and self._pin_blocking_video():
                return False
            if rec_generation is not None and self._recording is not None and self._recording.generation != rec_generation:
                return False
            if observation is not None and (
                not self._observation_ready()
                or (self.companion is not None and self.companion.observation_revision() != observation)
            ):
                return False
            return await_reply or not self._recording_active()

        if observation is not None and getattr(self.provider, "send_video_frame", None) is not None:
            async with self._image_lock:
                live_video = getattr(self.provider, "send_video_frame", None)
                if live_video is None or not self._provider_connected or self._renewing or not allowed():
                    return False
                delivered = await live_video(image, allowed=lambda: self._provider_connected and not self._renewing and allowed())
            if not delivered:
                return False
            self.stats["images_sent"] += 1
            self.stats["proactive_images_sent"] += 1
            return True

        # Gemini paces frames. Both the wait and a Bidi source label can outlast permission or the start of REC.
        image_slot = getattr(self.provider, "image_slot", None)
        slot = image_slot() if image_slot is not None else nullcontext(self.provider.send_image)
        async with slot as send:
            if image_slot is not None and not self._continuous and context:
                if not allowed():
                    return False
                await self.provider.send_context(context)
            async with self._image_lock:
                if image_slot is not None and tool is not None:
                    await self._check_frame(*tool, revision, view)
                if not allowed():
                    return False
                # Requested tool images keep priority until their response completes when sharing one image stream.
                if await_reply and getattr(self.provider, "send_video_frame", None) is None:
                    self._visual_reply_pending = True
                if image_slot is not None:
                    await send(image)
                elif not await_reply and getattr(self.provider, "send_background_image", None) is not None:
                    await self.provider.send_background_image(image, context=context, allowed=allowed)
                else:
                    await send(image, context=context)
            self.stats["images_sent"] += 1
            if observation is not None:
                self.stats["proactive_images_sent"] += 1
            else:
                self._log(f"[realtime] picture sent to the model ({self.stats['images_sent']} in this conversation)")
            return True

    def _recording_active(self) -> bool:
        return self._recording is not None and self._recording.active is True

    def _proactive_video_eligible(self) -> bool:
        return (
            self.proactive_vision
            and self.config.share_images
            and not self._recording_active()
            and self.vision.mode == "on-demand"
            and (self.companion is None or self.companion.views.default()["source"] == "pocket")
            and not self._ended.is_set()
            and not self._renewing
            and self._ending_since is None
        )

    def _proactive_active(self) -> bool:
        return self._proactive_video_eligible() and (
            getattr(self.provider, "send_video_frame", None) is None or getattr(self.provider, "proactive_video", False)
        )

    def _pin_blocking_video(self) -> bool:
        return (self._pin_waiting_for_voice if self._continuous else self._pin_answer_at is not None) or (
            self._pin_pad is not None and self._pin_pad.showing
        )

    def _observation_ready(self) -> bool:
        return (
            self._proactive_active()
            and (
                self._continuous
                or getattr(self.provider, "observes_while_speaking", False)
                or (not self._interaction_active and not self.out.speaking())
            )
            and not self._tool_tasks
            and not self._visual_reply_pending
            and not self._pin_blocking_video()
        )

    async def _stop_live_video_locked(self) -> None:
        stop_video = getattr(self.provider, "stop_video", None)
        if stop_video is None or not self._provider_connected or self._renewing:
            return
        if self._proactive_active() and not self._pin_blocking_video():
            return
        await stop_video()

    async def _stop_live_video(self) -> None:
        if getattr(self.provider, "stop_video", None) is None or not self._provider_connected or self._renewing:
            return
        async with self._image_lock:
            await self._stop_live_video_locked()

    async def _observe_camera(self) -> None:
        """One in-flight capture, using the existing preview. Never queue a video backlog or call action tools."""
        if self.companion is not None:
            from ..companion.views import POCKET_CONTEXT

            context = POCKET_CONTEXT + " Background coaching observation only."
        else:
            context = (
                f"Current camera: {self.config.camera_profile}, room: {self.config.room}, place: {self.config.place}. "
                "Background conversation observation only."
            )

        while True:
            changed = self._recording.changed if self._recording is not None else None
            if self._observation_ready():
                revision = self.vision.revision
                view_revision = self.companion.observation_revision() if self.companion is not None else 0
                rec_generation = self._recording.generation if self._recording is not None else None
                if view_revision is not None:
                    try:
                        image = await asyncio.get_running_loop().run_in_executor(
                            self._observe_executor, self._runner.camera_picture
                        )
                    except TimeoutError as exc:
                        # People walking past or a turning head: no still picture this time, the next one tries again.
                        self._log(f"[realtime] observation skipped: {exc}")
                        image = None
                    if image is not None:
                        await self._send_picture(
                            image,
                            revision,
                            context,
                            await_reply=False,
                            observation=view_revision,
                            rec_generation=rec_generation,
                        )
            if not self._proactive_active() or self._pin_blocking_video():
                await self._stop_live_video()
            # Waiting after capture/send bounds both the rate and outstanding work, even on a slow connection.
            if changed is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(changed.wait(), OBSERVATION_SECONDS)
            else:
                await asyncio.sleep(OBSERVATION_SECONDS)

    def _catalog(self, *, continuing: bool = False) -> Tuple[List[ToolSpec], str]:
        """The tools and instructions of this conversation, made when it connects (maybe hours after run() began):
        whether the owner has a PIN is read then, and the PIN check itself reads it again each time."""
        self._pin_set = bool(pin.current())
        spoken_pin = not self._continuous or getattr(self._attention, "transcribe", None) is not None
        tools = build_tools(
            self.config,
            self.provider.supports_images,
            self._find_person,
            self.body_language,
            self._web_search_tool,
            self._heard_tools,
            mosaic=bool(self._rooms),
            places=self._places,
            pin_set=self._pin_set,
            spoken_pin=spoken_pin,
            keypad=self._pin_pad_factory is not None,
            volume=self._volume is not None,
            skip_turn=self.provider.silent_turns,
            # A pet in a house keeps a diary of it (the inner mind and house scans write it).
            diary=self.companion is None,
            games=self._play_game is not None,
        )
        if self.companion is not None:
            tools = self.companion.catalog(tools)
        if getattr(self.provider, "renewable", False) or self._recording is not None:
            tools.append(HISTORY_TOOL)
        if not self.provider.supports_images:
            tools = [tool for tool in tools if tool.name not in (*VISION_TOOLS, "vision_settings", "camera_subject_challenge")]
        self._tool_specs = {tool.name: tool for tool in tools}
        searches = self.provider.web_search or self._web_search_tool
        instructions = build_instructions(
            self.config,
            self.vision.mode,
            self._find_person,
            self.body_language,
            searches,
            self._heard_tools,
            supports_images=self.provider.supports_images,
            rooms=self._rooms,
            places=self._places,
            pin_set=self._pin_set,
            spoken_pin=spoken_pin,
            keypad=self._pin_pad_factory is not None,
            proactive_vision=self.proactive_vision,
        )
        if self.companion is not None:
            instructions = self.companion.instructions(self.vision.mode)
            if self._continuous:
                instructions += (
                    " Use voice_status and vision_sources to check current routes after manual changes. "
                    "Observation frames show the Pocket. Tool results identify requested images. "
                    "For show_suggestion, the pending tool result tells you when the image is displayed or why it failed."
                )
            if not self.provider.supports_images:
                instructions += " This voice model cannot interpret images. Visual target selection and gesture identification require a vision-capable voice model; tracking status and stopping remain available."
            if searches:
                instructions += " " + WEB_SEARCH_GUIDANCE
        if self.config.product_instructions:
            instructions += "\n\n" + self.config.product_instructions
        # The person's own preferences come after the product's, which they may color but not change.
        if self._play_game is not None:
            instructions += "\n\n" + (paths.data_file("games") / f"voice.{self.config.language}.md").read_text(encoding="utf-8")
        # An audio-only voice has no vision_settings to close the eyes with.
        if self._close_eyes is not None and "vision_settings" in self._tool_specs:
            instructions += "\n\n" + (paths.data_file("panel") / f"eyes.{self.config.language}.md").read_text(encoding="utf-8")
        if self.companion is not None and self.companion.preferences is not None and self.companion.preferences.custom:
            instructions += "\n\n" + self.companion.preferences.custom_block()
        # After every text that may be written in another language, so that the chosen language holds.
        if self.companion is not None:
            instructions += "\n\n" + self.companion.language_rule(self.config.language)
        if self.proactive_vision:
            instructions += "\n\n" + (
                POCKET_COACHING_INSTRUCTIONS if self.companion is not None else CAMERA_OBSERVATION_INSTRUCTIONS
            )
        if self._recording is not None:
            instructions += (
                " During native recording, answer the single named request and give no unsolicited coaching."
                " Normal conversation resumes when recording stops."
            )
        if not continuing and self._opening is None and self.opened_because == "name":
            instructions += "\n\n" + CALLED_CUE
            if self._find_person and self.vision.mode == "on-demand":
                instructions += " Your head will look for them; if the search cannot find them, ask where they are."
        if self.name_only:
            instructions += (
                "\n\nIn this session only your name opens a conversation, because a TV or a film may be playing and "
                "people may talk among themselves: much of what you hear is not for you. Answer only what someone says "
                "to you. When what you hear is the TV or people talking to each other, say nothing at all"
                + (" (skip_turn). " if self.provider.silent_turns else ". ")
            )
            if self.companion is None and not self.proactive_vision:
                instructions += (
                    "Once they have what they asked for, or they stop talking to you, say a very short goodbye and call "
                    "end_conversation: they are busy with something else."
                )
        instructions += (
            f"\n\nActive voice provider: {self.provider.name}. Model: {self.provider.model}. "
            f"Opening gate: {self.gate}. Idle timeout: {self.idle_timeout:g} seconds. "
            f"Maximum conversation length: {self.max_minutes:g} minutes. "
            f"Head movement: {'simulated' if self._runner.dry_run else 'physical'}. "
        )
        if self.companion is not None:
            instructions += "Your voice plays through the phone or headset, " + (
                f"at {self._volume.percent}% of the phone's own volume; speaker_volume changes that, and above 100% "
                "only the phone's volume buttons go."
                if self._volume is not None
                else "at the phone's own volume, which the user controls on that device."
            )
        else:
            instructions += f"Configured camera speaker volume: {self.config.speaker_volume:.0%}. " + (
                f"Your voice plays at {self._volume.percent}% of it; speaker_volume changes that."
                if self._volume is not None
                else "The conversation tools cannot change the speaker volume."
            )
        self._runner.pin_tools = ("verify_pin" in self._tool_specs, "pin_pad" in self._tool_specs)
        return tools, instructions

    def _start_background(self, work: Awaitable[None]) -> None:
        """A task that ends with the conversation; its failure ends the session like a tool's."""
        task = asyncio.ensure_future(work)
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_done)

    def current_audience(self) -> Audience:
        """Who the conversation is with now: asked again at every line someone says, every memory tool and when
        it ends, since someone may come or go (or the person who called is found after it opened)."""
        audience = self.audience if self._audience is None else self._audience()
        self.audience = audience
        if not self.audiences or self.audiences[-1] != audience:
            self.audiences.append(audience)
        return audience

    def _opening_context(self) -> Tuple[str, List[Tuple[str, str]]]:
        self.audiences = []
        # Who it opens with decides its history and the owner's tools for the whole conversation: not a guest
        # only because the head just turned (the pet acknowledged its name already).
        deadline = time.monotonic() + OPENING_LOOK_SECONDS
        while not self.current_audience().looked and time.monotonic() < deadline and not self._ended.is_set():
            time.sleep(0.5)
        self.conversation_id = f"{self.config.now().isoformat(timespec='minutes')}~{uuid.uuid4().hex[:6]}"
        self._runner.meet(self.current_audience, self.conversation_id, self.audience)
        house = self._house_context()
        carried = "" if self._carry_on is None else self._carry_on(self)
        self._carried_context = carried
        history = [] if self._history is None else list(self._history(self.audience))
        return "\n\n".join(part for part in (house, carried) if part), history

    def _house_context(self) -> str:
        from ..mind.camera_model import model_named
        from ..mind.house import HouseDiary, HouseMap, house_prompt

        camera = self.config.camera_profile
        parts = []
        if self.companion is None:
            model = model_named(self.config.camera_model)
            # The diary is the house's: for its people only (the house_diary tool asks the same).
            diary = HouseDiary(camera) if self.audience.only_household else None
            parts.append(house_prompt(self.body.position(), model, HouseMap(camera), diary))
        block = memory.memory_block(self.audience)
        if block:
            parts.append(block)
        if self._context is not None:
            parts.append(self._context(self.audience))
        return "\n\n".join(part for part in parts if part)

    def _take_output(self) -> None:
        if self._prepare is not None:
            self._prepare(self._start_output)
        else:
            self._start_output()

    def _start_output(self) -> None:
        self.out.start_playback()
        if (
            self._opening is None
            and self.opened_because == "name"
            and not self._previous_seconds
            and not self._recording_active()
        ):
            self.out.mix(self._runner.sound_pcm(CALLED_SOUND))

    def _drop_waiting_audio(self) -> None:
        """Room audio queued while connecting, before the pet said a word: not for the model."""
        while not self._chunks.empty():
            if self._chunks.get_nowait() is None:
                self._chunks.put_nowait(None)  # the source ended: the send loop must still see it
                return

    async def _wait_for_voice(self) -> List[bytes]:
        """The preroll once someone spoke; [] when request_stop() or open_now() came first."""
        self._log("[realtime] listening for a voice before connecting (Ctrl-C to quit)")
        from .processing import SpeechActivity

        activity = SpeechActivity(self.mic.sample_rate) if self._local_activity else None
        gate = VoiceGate(self.mic.sample_rate, noise_rms=self._vad.noise, speech_activity=activity)
        stopped = asyncio.create_task(self._ended.wait())
        opened = asyncio.create_task(self._open_requested.wait())
        with self._gate_lock:
            self.waiting = True
        recording_phrase = None
        generation = None
        changed_at = 0.0
        try:
            while True:
                chunk_task = asyncio.create_task(self._chunks.get())
                await asyncio.wait([chunk_task, stopped, opened], return_when=asyncio.FIRST_COMPLETED)
                if stopped.done() or opened.done():
                    chunk_task.cancel()
                    return []
                item = chunk_task.result()
                if item is None:
                    self.mic.level()
                    raise RuntimeError("The audio source ended before anyone spoke")
                captured, chunk, rms = item
                if self._recording is not None:
                    if self._recording.active is None:
                        continue
                    if generation != self._recording.generation:
                        generation = self._recording.generation
                        changed_at = self._recording.changed_at
                        recording_phrase = RecordingPhrase(self.mic.sample_rate) if self._recording.active else None
                        gate.reset()
                    if captured < changed_at or (recording_phrase is not None and captured < self._standby_since):
                        continue
                    if recording_phrase is not None:
                        self._observe_reply_pause(captured, chunk, rms)
                        prefix = recording_phrase.feed(chunk, rms)
                        if prefix is None or self._clock() - captured > MAX_RECORDING_PREFIX_AGE:
                            continue
                        named = await self._check_recording_name(prefix, stopped)
                        if named and generation == self._recording.generation and not self._ended.is_set():
                            self._record_phrase = recording_phrase
                            self._record_generation = generation
                            self.opened_because = "name"
                            return prefix
                        continue
                    if self._previous_seconds:
                        self.opened_because = "recording_stopped"
                        # This first free-speech chunk goes straight to the provider as preroll.
                        answering = self._reply is not None and self._reply.feed(chunk, rms)
                        self._awaiting_post_rec_speech = not (answering or self._vad.voiced(rms))
                        return [chunk]
                trusted = self._input_gate is None or self._input_gate() is None
                if gate.feed(chunk, rms, trusted):
                    with self._gate_lock:
                        if self._opening is not None:
                            return []  # the pet opened the conversation itself a moment ago: its cue comes first
                        self._deciding = True
                    answered = False
                    try:
                        if gate.sense.floor is not None:
                            self._vad.noise = gate.sense.floor
                        if self._attention_now:
                            self._attention = self._attention_now()
                        if self._attention is None:
                            heard: Optional[List[bytes]] = gate.preroll()
                        else:
                            heard = await self._addressed(gate.preroll(), stopped, opened)
                            if heard is not None and self._input_gate is not None and self._input_gate() is not None:
                                heard = None
                        if self._recording is not None and generation != self._recording.generation:
                            continue
                        answered = heard is not None and await self._answers(heard)
                    finally:
                        with self._gate_lock:
                            self._deciding = False
                            if answered:
                                self.waiting = False
                    if answered:
                        return heard
                    gate.reset()
        finally:
            with self._gate_lock:
                self.waiting = False
            stopped.cancel()
            opened.cancel()

    async def _check_recording_name(self, prefix: list[bytes], stopped: asyncio.Task) -> bool:
        # A slow CPU may still be decoding the prefix when someone stops recording or ends voice.
        changed = asyncio.create_task(self._recording.changed.wait())
        check = asyncio.create_task(asyncio.to_thread(self._attention.starts_with_name, b"".join(prefix), self.mic.sample_rate))
        try:
            done, _ = await asyncio.wait((check, changed, stopped), return_when=asyncio.FIRST_COMPLETED)
            return check in done and check.result()
        finally:
            changed.cancel()
            check.cancel()
            await asyncio.gather(changed, check, return_exceptions=True)

    async def _answers(self, heard: List[bytes]) -> bool:
        """Whether this camera answers a voice that was for the pet, or another camera of the place does."""
        if self._claim is None:
            return True
        seconds = sum(chunk_ms(chunk, self.mic.sample_rate) for chunk in heard) / 1000.0
        loop = asyncio.get_running_loop()
        answering = await loop.run_in_executor(None, self._claim, seconds)
        if answering is None:
            return True
        self.opened_because = ""
        now = self._clock()
        if now - self._yielded_logged_at >= IGNORED_LOG_SECONDS:
            self._yielded_logged_at = now
            self._log(f"[realtime] this voice is for the camera {answering!r} of this place, or came from it; not answering")
        return False

    async def _addressed(self, preroll: List[bytes], *stop_tasks: "asyncio.Task[Any]") -> Optional[List[bytes]]:
        """The audio to send if this voice is for the pet (someone faces it or says its name), else None."""
        attention = self._attention
        loop = asyncio.get_running_loop()
        if await loop.run_in_executor(None, attention.looking):
            self.opened_because = "looking"
            return preroll
        heard = list(preroll)
        listened_ms = 0.0
        while listened_ms < NAME_LISTEN_SECONDS * 1000.0:
            chunk_task = asyncio.create_task(self._chunks.get())
            await asyncio.wait([chunk_task, *stop_tasks], return_when=asyncio.FIRST_COMPLETED)
            if not chunk_task.done():
                chunk_task.cancel()
                return None
            item = chunk_task.result()
            if item is None:
                self._chunks.put_nowait(None)  # the source ended: the caller sees it next
                return None
            if self._input_gate is not None and self._input_gate() is not None:
                return None
            heard.append(item[1])
            listened_ms += chunk_ms(item[1], self.mic.sample_rate)
            if await loop.run_in_executor(None, attention.looking):
                self.opened_because = "looking"
                return heard
        named = await loop.run_in_executor(None, attention.name_in, b"".join(heard), self.mic.sample_rate)
        if named:
            self.opened_because = "name"
            return heard
        now = self._clock()
        if now - self._ignored_logged_at >= IGNORED_LOG_SECONDS:
            self._ignored_logged_at = now
            if self.name_only:
                self._log("[realtime] voices, but nobody says my name; not answering")
            else:
                self._log(
                    "[realtime] voices, but nobody looks at me"
                    + (" or says my name" if named is not None else " (no name check without a local STT)")
                    + "; not answering"
                )
        return None

    async def _converse(self, limit_seconds: float, limited_by_budget: bool) -> None:
        loops = [
            asyncio.create_task(self._send_loop()),
            asyncio.create_task(self._receive_loop()),
            asyncio.create_task(self._timer_loop(limit_seconds, limited_by_budget)),
        ]
        if self.proactive_vision:
            loops.append(asyncio.create_task(self._observe_camera()))
        ended = asyncio.create_task(self._ended.wait())
        try:
            done, _ = await asyncio.wait([*loops, ended], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task is not ended and task.exception() is not None:
                    raise task.exception()  # type: ignore[misc]
            if self._failure is not None:
                raise self._failure
        finally:
            for task in [*loops, ended, *self._tool_tasks]:
                task.cancel()
            await asyncio.gather(*loops, ended, *self._tool_tasks, return_exceptions=True)
        self._log(
            f"[realtime] conversation ended: {self._end_reason}"
            if self._ended.is_set()
            else "[realtime] recording: local standby"
        )

    def _finish(self, reason: str) -> None:
        if not self._end_reason:
            self._end_reason = reason
        self._ended.set()

    def _fail(self, exc: BaseException) -> None:
        if self._failure is None:
            self._failure = exc
        self._finish("error")

    async def _farewell(self) -> None:
        self.out.mix(self._runner.sound_pcm(FAREWELL_SOUND))
        await asyncio.get_running_loop().run_in_executor(None, self.out.flush, FAREWELL_FLUSH_TIMEOUT_SECONDS)

    def _checkpoint(self, now: float) -> float:
        """Charge the time since the last checkpoint; returns today's minutes, other sessions included."""
        minutes = max(0.0, now - self._charged_until) / 60.0
        self._charged_until = now
        return usage.charge(self._day, minutes)["minutes"]

    # --- microphone -> provider ----------------------------------------------------------

    def _output_level(self) -> float:
        return self.out.recent_level(self._echo_window)

    def _start_voice(self, preroll: list[bytes] | None = None) -> None:
        self._local_turn += 1
        self._quiet_ms = 0.0
        self._fresh_voice_heard = True
        self._awaiting_post_rec_speech = False
        self.provider.speech_started(self._local_turn)
        if preroll and self._record_phrase is not None and self._reply is not None:
            # The local REC gate has already admitted exactly this phrase by name.
            self._reply.turn = self._local_turn
            self._reply.phrase = self._record_phrase
            self._reply.pcm = list(preroll)
            self._reply.done.clear()
            self._reply.finish_if_quiet()
        elif preroll and self._reply is not None and self._reply.phrase.prefix:
            self._reply.turn = self._local_turn

    def _observe_reply_pause(self, captured: float, chunk: bytes, rms: float) -> None:
        reply = self._reply
        if reply is not None and captured > reply.delivered:
            reply.discard_partial()
            reply.phrase.observe_pause(chunk, rms)

    def _capture_reply(self, captured: float, chunk: bytes, rms: float) -> bool:
        """Whether this microphone chunk entered a locally admitted answer."""
        reply = self._reply
        if reply is None or captured <= reply.delivered:
            return False
        if self._recording_active():
            if reply.phrase is not self._record_phrase:
                return False  # Wait for the next named REC request.
            reply.pcm.append(chunk)
        elif reply.feed(chunk, rms):
            self._start_voice()
            reply.turn = self._local_turn
            if reply.identity == "pin" and self._unidentified_pin_turn is None:
                # Never replace an unidentified answer. Its late captions could still
                # contain digits even after a later voice or keypad check succeeds.
                self._unidentified_pin_turn = reply.turn
        included = reply.turn >= 0 and not reply.done.is_set()
        reply.finish_if_quiet()
        if reply.identity == "pin" and reply.done.is_set():
            # Release proactive vision. A clarification or a failed check can still be
            # followed by a fresh answer before the challenge expires.
            self._pin_waiting_for_voice = False
        return included

    async def _send_loop(self) -> None:
        while True:
            item = await self._chunks.get()
            if item is None:
                self.mic.level()
                self._finish("audio_ended")
                return
            # The pump keeps collecting microphone audio while a provider connection is replaced.
            async with self._provider_lock:
                disconnected = not self._provider_connected
                sent = False if disconnected else await self._send_chunk(item)
            if disconnected:
                await self._ended.wait()
                return
            if self._audio_catchup and sent:
                age = self._clock() - item[0]
                if age > 0.2:
                    # GPT-Live rejects large bursts above 1.2x real time. Keep every buffered word.
                    await asyncio.sleep(chunk_ms(item[1], self.mic.sample_rate) / 1150.0)
                else:
                    self._audio_catchup = False

    async def _send_chunk(self, item: MicItem) -> bool:
        assert item is not None
        rate = self.mic.sample_rate
        captured, chunk, rms = item
        self._mic_queue_max_age = max(self._mic_queue_max_age, self._clock() - captured)
        duration = chunk_ms(chunk, rate)
        if self._recording is not None:
            if captured < self._recording.changed_at:
                return False
            if self._recording.active:
                phrase = self._record_phrase
                if phrase is None or self._record_generation != self._recording.generation or phrase.ended:
                    self._observe_reply_pause(captured, chunk, rms)
                    # Providers with server-side endpointing still need silence to finish this turn.
                    if self._audio_catchup and self._clock() - captured > 0.2:
                        return False
                    await self.provider.send_audio(bytes(len(chunk)), rate)
                    return True
                if phrase.continue_input(chunk, rms):
                    self._record_reply_done = False
        if (
            self.companion is not None
            and self.companion.audio_check is not None
            and self.companion.audio_check.discards(captured)
        ):
            return False
        if self._speech_activity is not None:
            await self._send_speech(chunk)
            return True
        if self.companion is not None and self.companion.routed_speech is not None and self.out.phrase_active():
            self._phrase_voiced_ms = self._phrase_voiced_ms + duration if self._vad.voiced(rms) else 0.0
            if self._barge_in_enabled and self._phrase_voiced_ms >= BARGE_IN_MS:
                self._phrase_voiced_ms = 0.0
                await self._barge_in()
        else:
            self._phrase_voiced_ms = 0.0
        if self._ending_since is not None:
            await self.provider.send_audio(bytes(len(chunk)), rate)
            return True
        # Audio recorded during the quiet handoff cannot contain the new provider's speaker echo.
        speaking = self.out.speaking() and not self._barged and captured >= self._renewed_at
        if self._continuous or self._echo_cancelled:
            decision = "pass"
        elif self._local_speech is not None:
            decision = "mute" if speaking and not self._barge_in_enabled else "pass"
        else:
            decision = self._duplex.decide(rms, duration, speaking, self._output_level())
        if decision == "pass":
            if self._local_speech is not None:
                local_change = self._local_speech.feed(chunk)
                voiced = self._local_speech.active
                if not self._continuous:
                    if speaking and self._barge_in_enabled and self._local_speech.voiced:
                        self._local_barge_ms += duration
                        if self._local_barge_ms >= self._local_speech.onset_ms:
                            self._local_barge_ms = 0.0
                            await self._barge_in()
                    else:
                        self._local_barge_ms = 0.0
            else:
                local_change = None
                voiced = self._vad.voiced(rms)
            if (
                self._reply is not None
                and self.companion is not None
                and not self.companion.awaiting_confirmation(self._reply.identity)
            ):
                self._reply = None
            if voiced:
                self._last_activity = self._clock()
                if self._continuous:
                    # Track new microphone onsets even while a code is being delivered.
                    # Once a challenge is armed, its own post-delivery pause gates the answer.
                    if not self._fresh_voice_heard or (
                        not self._recording_active()
                        and self._reply is None
                        and (local_change == "start" or self._quiet_ms >= RecordingPhrase.pause_seconds * 1000)
                    ):
                        self._start_voice()
                    self._quiet_ms = 0.0
                else:
                    self._fresh_voice_heard = True
                    if self._awaiting_post_rec_speech:
                        self._fresh_voice_required = self._awaiting_post_rec_speech = False
            elif self._continuous:
                self._quiet_ms += duration
            if self._continuous and (self._reply is not None or self._pin_waiting_for_voice):
                included = self._capture_reply(captured, chunk, rms)
                if not included and (self._reply is None or self._reply.identity == "pin") and any(chunk):
                    # The provider hears this audio even before a real pause. A low level
                    # cannot rule out a PIN. No admitted turn can identify this fragment.
                    self._unidentified_pin_turn = -1
            if not speaking:
                self._listen(chunk, duration)
            await self.provider.send_audio(chunk, rate)
        elif decision == "mute":
            if self._local_speech is not None:
                self._local_speech.reset()
                self._local_barge_ms = 0.0
            else:
                self._remember_muted(chunk, duration)
            await self.provider.send_audio(bytes(len(chunk)), rate)
        else:
            await self._barge_in()
            self._last_activity = self._clock()
            self._fresh_voice_heard = True
            for muted in self._muted:
                await self.provider.send_audio(muted, rate)
            self._muted.clear()
            self._muted_ms = 0.0
            await self.provider.send_audio(chunk, rate)
        return True

    async def _send_speech(self, chunk: bytes) -> None:
        """Send cleaned speech with explicit activity; interrupt locally before waiting on the provider."""
        activity = self._speech_activity
        assert activity is not None
        if self._ending_since is not None or (not self._barge_in_enabled and self.out.speaking()):
            if activity.active:
                await self.provider.send_activity(False)
            activity.reset()
            self._speech_preroll.clear()
            return
        was_active = activity.active
        change = activity.feed(chunk)
        if not was_active:
            self._speech_preroll.append(chunk)
        if change == "start":
            if self.out.speaking() and not self._barged:
                await self._barge_in()
            await self.provider.send_activity(True)
            for frame in self._speech_preroll:
                self._listen(frame, chunk_ms(frame, self.mic.sample_rate))
                await self.provider.send_audio(frame, self.mic.sample_rate)
            self._speech_preroll.clear()
        elif was_active:
            self._listen(chunk, chunk_ms(chunk, self.mic.sample_rate))
            await self.provider.send_audio(chunk, self.mic.sample_rate)
        if was_active or activity.active:
            self._last_activity = self._clock()
        if change == "end":
            await self.provider.send_activity(False)

    def _listen(self, chunk: bytes, duration: float) -> None:
        if self._voice_style is None:
            return
        self._heard_audio.append(chunk)
        self._heard_ms += duration
        while self._heard_audio and self._heard_ms - chunk_ms(self._heard_audio[0], self.mic.sample_rate) >= HEARD_SECONDS * 1000:
            self._heard_ms -= chunk_ms(self._heard_audio.popleft(), self.mic.sample_rate)

    def _reply_volume(self) -> float:
        """The gain of the reply that starts now: soft when the person whispered (a reply that follows no new
        voice, after a tool, keeps the volume of the one before)."""
        if self._voice_style is None or not self._heard_audio:
            return self._reply_gain
        style = self._voice_style(b"".join(self._heard_audio), self.mic.sample_rate)
        self._heard_audio.clear()
        self._heard_ms = 0.0
        if style is None:
            return self._reply_gain
        gain = WHISPER_REPLY_GAIN if style.whisper else 1.0
        if gain != self._reply_gain:
            self._log("[realtime] they whisper: the pet answers softly" if style.whisper else "[realtime] normal voice again")
        if style.whisper:
            self.stats["whispered_replies"] += 1
        return gain

    def _remember_muted(self, chunk: bytes, duration: float) -> None:
        self._muted.append(chunk)
        self._muted_ms += duration
        while self._muted and self._muted_ms - chunk_ms(self._muted[0], self.mic.sample_rate) >= UNMUTE_REPLAY_SECONDS * 1000:
            self._muted_ms -= chunk_ms(self._muted.popleft(), self.mic.sample_rate)

    async def _barge_in(self) -> None:
        dropped = self.out.clear()
        if self._current_turn:
            self._cancelled_turns.add(self._current_turn)
        self._barged = True
        self._local_barge_ms = 0.0
        self.stats["barge_ins"] += 1
        self._log("[realtime] barge-in: the pet stops talking")
        await self.provider.cancel(dropped)

    # --- provider -> speaker, tools --------------------------------------------------------

    async def _receive_loop(self) -> None:
        while not self._ended.is_set():
            provider = self.provider
            async for event in provider.events():
                await self._on_event(event)
            if self._renewing:
                self._provider_drained.set()
                await self._provider_ready.wait()
                if not self._provider_connected:
                    # The renewal task owns setup errors and cancellation. Do not read an unopened adapter
                    # or replace its useful exception with an event-stream error.
                    await self._ended.wait()
                    return
            if provider is self.provider and not self._ended.is_set():
                raise RuntimeError(f"{provider.name} ended the conversation unexpectedly")

    async def _on_event(self, event: RealtimeEvent) -> None:
        if event.kind == "audio":
            self._on_audio(event)
        elif event.kind == "speech_started":
            # A real voice boundary can arrive between spoken updates, without an interruption.
            if self._continuous:
                self._speech_turn = int(event.turn)
                self._fresh_voice_required = False
            else:
                self._flush_transcripts()
                self._pin_waiting_for_voice = False
            self._last_activity = self._clock()
        elif event.kind in ("transcript_start", "transcript_stop") or (self._continuous and event.kind == "transcript"):
            self._caption(event)
        elif event.kind == "transcript":
            # Input and output transcription can arrive interleaved for the same turn.
            if (
                self._interaction_active
                and event.role == "user"
                and self._pin_answer_at is not None
                and len(self.transcript) < self._pin_answer_at
            ):
                # Without a speech start, keep the possible PIN on its own private line. This is
                # not evidence of a new utterance for voice confirmations or another PIN attempt.
                self._store_transcripts()
            starts = event.role == "user" and not self._transcripts.get("user", "").strip()
            self._transcripts[event.role] = self._transcripts.get(event.role, "") + event.text
            self._last_activity = self._clock()
            if event.role == "user":
                if starts:
                    self._sample_audience()  # who is in view as they speak, not only when the answer ends
                if self._fresh_voice_heard:
                    self._fresh_voice_required = False
                self._speech_update.set()
        elif event.kind == "tool_call":
            if self._renewing:
                raise RuntimeError("A provider issued a late action during session renewal; it was not executed")
            self._start_tool(event)
        elif event.kind == "interrupted":
            self._record_reply_done = False
            self._flush_transcripts()
            self._last_activity = self._clock()
            # After a local barge-in the voice is already cut; only the provider's own interruptions remain.
            if self.out.speaking() and not self._barged:
                self.stats["interruptions"] += 1
                self._log(f"[realtime] {self.provider.name} heard someone over the voice: it stops")
                if event.turn or self._current_turn:
                    self._cancelled_turns.add(event.turn or self._current_turn)
                await self.provider.cancel(self.out.clear())
        elif event.kind == "interaction_active":
            self._interaction_active = True
            self._record_reply_done = False
            if not self._continuous and self._transcripts["assistant"]:
                self._transcripts["assistant"] += " "
        elif event.kind in ("turn_complete", "interaction_idle"):
            if self._interaction_active:
                self._interaction_active = False
                self._last_activity = self._clock()
            if self._recording_active():
                # Idle can arrive during the final local pause. Further speech or a new tool clears it.
                # The REC timer still requires the admitted phrase, tools and playback to finish.
                self._record_reply_done = True
            self._visual_reply_pending = False
            if event.kind == "turn_complete":
                self._flush_transcripts()
            self.stats["turns"] += 1
        elif event.kind == "usage":
            self._on_usage(event.usage or {})
        elif event.kind in ("paused", "resumed"):
            self._log(f"[realtime] session.{event.kind}")
        elif event.kind == "error":
            if event.fatal:
                raise RuntimeError(event.message)
            self.stats["errors"].append(event.message)
            self._log(f"[realtime] provider warning: {event.message}")
        elif event.kind == "go_away":
            if self.provider.resumable():
                self._log("[realtime] the provider is rotating the connection; resuming the same conversation")
                if self._continuous:
                    # Stop cancels this receiver, but close still needs the same attachment for interaction.complete.
                    self._rotation = asyncio.create_task(self._resume_provider())
                    await asyncio.shield(self._rotation)
                    self._rotation = None
                else:
                    await self._resume_provider()
            else:
                self._finish("provider_go_away")

    def _waiting_for_voice(self) -> bool:
        return self._continuous and self._fresh_voice_required and (self._opening is None or self._previous_seconds > 0)

    def _on_audio(self, event: RealtimeEvent) -> None:
        if self._waiting_for_voice():
            # Silent history can still prompt speech. Suppress the tail of this segment too.
            self._cancelled_turns.add(event.turn)
            return
        if event.turn in self._cancelled_turns or self._skipped_speech_turn == self._speech_turn:
            return
        if event.rate != self.out.sample_rate:
            raise RuntimeError(f"{self.provider.name} sent {event.rate} Hz audio to a {self.out.sample_rate} Hz output")
        if event.turn != self._current_turn:
            self._current_turn = event.turn
            self._barged = False
            self._local_barge_ms = 0.0
            self._reply_gain = self._reply_volume()
        self.out.write(event.pcm if self._reply_gain >= 1.0 else scale_pcm16(event.pcm, self._reply_gain))
        self._audio_speech_turn = self._speech_turn
        self.stats["audio_out_seconds"] += len(event.pcm) / 2 / event.rate

    def _on_usage(self, counters: Dict[str, Any]) -> None:
        stats = self.stats["usage"]
        stats["events"] += 1
        stats["last"] = counters
        for key, value in counters.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                stats["sum"][key] = stats["sum"].get(key, 0) + value
                self._segment_usage[key] = self._segment_usage.get(key, 0) + value

    def _final_usage(self, counters: Dict[str, float]) -> None:
        self.stats["usage"]["final"] = counters
        for key, value in counters.items():
            # Final counters replace this provider segment's deltas, not the whole conversation's usage.
            self.stats["usage"]["sum"][key] = self.stats["usage"]["sum"].get(key, 0) + value - self._segment_usage.get(key, 0)
            self._segment_usage[key] = value

    def _caption(self, event: RealtimeEvent) -> None:
        """Caption streams can overlap. A stopped caption is text, never evidence of a new speaker."""
        role = event.role
        if event.kind == "transcript_start":
            if role == "assistant" and self._waiting_for_voice():
                return
            self._captions[event.turn] = (role, "")
            return
        if event.turn not in self._captions:
            return  # The adapter validates starts. This caption began before microphone admission.
        with self._lines_lock:
            _, text = self._captions[event.turn]
            if event.kind == "transcript_stop":
                del self._captions[event.turn]
                shown = self._store_line(role, " ".join(text.split()))
            else:
                text += event.text
                self._captions[event.turn] = (role, text)
                self._last_activity = self._clock()
                shown = ""
            self._transcripts[role] = " ".join(value for source, value in self._captions.values() if source == role)
            # Duplex gives captions no microphone offsets. For an unchecked spoken PIN any
            # number might be a late fragment, even after an unrelated new utterance.
            if role == "user" and self._pin_answer_at is None and (self._unverified_pin or self.pins_tried):
                if any(
                    self._unverified_pin or any(digits in attempt for attempt in self.pins_tried)
                    for source, pending in self._captions.values()
                    if source == "user"
                    for digits in pin.spoken_digits(pending)
                ):
                    self._reserve_pin_answer(len(self.transcript))
        if shown:
            self._log_line(role, shown)

    def _flush_transcripts(self) -> None:
        self._speech_turn += 1
        self._speech_update.set()
        self._store_transcripts()
        self._captions.clear()

    def _store_transcripts(self) -> None:
        for role in ("user", "assistant"):
            with self._lines_lock:
                text = " ".join(self._transcripts[role].split())
                self._transcripts[role] = ""
                shown = self._store_line(role, text)
            if shown:
                self._log_line(role, shown)

    def _store_line(self, role: str, text: str) -> str:
        if not text:
            return ""
        shown = self._shown(len(self.transcript), role, text)
        self.transcript.append((self.config.now().isoformat(timespec="minutes"), role, text))
        return shown

    def _log_line(self, role: str, shown: str) -> None:
        self._log(f"{'you' if role == 'user' else self.pet_name}: {shown}")
        if role == "user":
            self._sample_audience()

    def _sample_audience(self) -> None:
        """Who is in view as someone speaks (current_audience), off the event loop: recognizing faces takes a
        moment. A failure is logged; the next memory tool or the end of the conversation raises it again. Lines
        that arrive while it closes are looked at by whoever keeps the conversation (live: _remember)."""
        if self._audience is None or self._ended.is_set():
            return
        future = asyncio.get_running_loop().run_in_executor(self._audience_executor, self.current_audience)

        def done(finished: "asyncio.Future[Audience]") -> None:
            if not finished.cancelled() and finished.exception() is not None:
                self._log(f"[realtime] could not tell who is in view: {finished.exception()}")

        future.add_done_callback(done)

    def _reserve_pin_answer(self, index: int) -> None:
        self.pin_asks.append((index, True))
        self._pin_answer_at = index

    def _shown(self, index: int, role: str, text: str) -> str:
        """Line ``index`` as the log shows it. With a PIN set, the owner's answer to a request for it is not shown,
        nor a line that says a PIN tried, and every long number is hidden (a PIN may come before the pet knows it
        is one)."""
        if not self._pin_set:
            return text
        if role == "user" and self._pin_answer_at is not None and index >= self._pin_answer_at:
            if self._pin_waiting_for_voice:
                # This could still be a late fragment of the original request. Protect it
                # and keep the next utterance private even if verify_pin never arrives.
                self._reserve_pin_answer(index + 1)
            else:
                self._pin_answer_at = None
            return "(not shown: the answer to a PIN request)"
        if pin.mentions(text, self.pins_tried):
            return "(not shown: it says a PIN)"
        return pin.masked(text)

    def _start_tool(self, event: RealtimeEvent) -> None:
        if event.call_id and event.call_id in self._active_calls:
            return
        completed = self._completed_calls.get(event.call_id) if event.call_id else None
        if completed is not None:
            name, result, silent = completed
            if name != event.name:
                raise RuntimeError("The provider reused a completed tool call ID for a different action")
            self._start_background(self.provider.send_tool_result(event.call_id, name, result, silent))
            return
        if event.call_id:
            self._active_calls.add(event.call_id)
        refusal = self._admit_tool(event.name, event.args)
        cancellation = self.companion.admit(event.name, event.args) if self.companion is not None and refusal is None else None
        if refusal is None and event.name == "skip_turn":
            # Cut playback now, before the receiver can queue another segment or a new request.
            self._skip_turn(event)
        capture_image = True
        if event.name == "look_at" or event.name in VIEW_MOVES:
            # A camera move skips its picture when the model chains it with the next one (look_after false).
            wanted = event.name == "look_at" or (event.args or {}).get("look_after", True) is not False
            capture_image = refusal is None and wanted and self.vision.mode == "on-demand"
        task = asyncio.create_task(
            self._run_tool(event, refusal, self.vision.revision, self._speech_turn, capture_image, cancellation)
        )
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_done)

    def _admit_tool(self, name: str, args: dict | None = None) -> Optional[str]:
        """None when the call may run; otherwise why it is refused (the model gets it as ok: false)."""
        if name not in self._tool_specs:
            return f"Unknown tool: {name}"
        if self._fresh_voice_required and name != HISTORY_TOOL.name:
            return "Connection renewed: wait for fresh microphone speech. Historical requests must not run again."
        if name in VISION_TOOLS and self.vision.mode == "off":
            return "Vision is off. Explain the setting. Only an explicit user request can change it."
        if name in MOTION_TOOLS:
            kind = motion_kind(name)
            if self._motions_pending[kind] >= MAX_PENDING_MOTIONS:
                return (
                    "busy: one movement is running and another one is waiting; call it again once they finish, "
                    "without saying anything about it"
                )
        cached_analysis = name == "camera_analyze_frame" and isinstance(args, dict) and set(args) == {"frame_id", "region"}
        if name in LOOK_TOOLS and not cached_analysis and not self._take_picture_slot():
            return f"look takes at most {LOOK_LIMIT} pictures per minute; answer from the last one or wait a little"
        if name in MOTION_TOOLS:
            self._motions_pending[motion_kind(name)] += 1
        return None

    def _take_picture_slot(self) -> bool:
        with self._looks_lock:
            now = self._clock()
            while self._looks and now - self._looks[0] >= LOOK_WINDOW_SECONDS:
                self._looks.popleft()
            if len(self._looks) >= LOOK_LIMIT:
                return False
            self._looks.append(now)
            return True

    def _head_waiting(self) -> bool:
        with self._heads_lock:
            return self._heads_queued > 0

    def _run_head_tool(
        self,
        name: str,
        args: Optional[Dict[str, Any]],
        revision: int,
        capture_image: bool = True,
        companion_cancellation: int | None = None,
    ) -> ToolOutcome:
        if name != "camera_zoom" or "factor" in (args or {}):
            with self._heads_lock:
                self._heads_queued -= 1
        with self._hold_gaze():
            outcome = self._runner.run(
                name, args, revision, capture_image=capture_image, companion_cancellation=companion_cancellation
            )
            if not self._ended.is_set() and outcome.result.get("ok") and self._on_tool is not None:
                self._on_tool(name, args or {})
            return outcome

    def _tool_done(self, task: "asyncio.Task[None]") -> None:
        self._tool_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self._fail(task.exception())  # type: ignore[arg-type]

    async def _run_tool(
        self,
        event: RealtimeEvent,
        refusal: Optional[str],
        revision: int,
        speech_turn: int,
        capture_image: bool,
        companion_cancellation: int | None = None,
    ) -> None:
        admitted_motion = refusal is None and event.name in MOTION_TOOLS
        asked_at, asking = len(self.transcript), bool(self._transcripts["user"].strip())
        if event.name == "verify_pin" and (not self._continuous or (asking and self._pin_answer_at is None)):
            self.pin_asks.append((asked_at, asking))
        try:
            sensitive = self._carries_a_pin(event)
            if refusal is not None:
                outcome = ToolOutcome({"ok": False, "error": refusal})
            elif sensitive is not None:
                outcome = ToolOutcome({"ok": False, "error": sensitive})
            elif event.name == "vision_settings":
                outcome = await self._vision_settings(event)
            elif event.name == "play_game" and self._play_game is not None:
                from ..panel.control import PanelError

                args = dict(event.args or {})
                game = args.pop("game", None)
                try:
                    if args.keys() - {"rounds", "kids"}:
                        raise PanelError("invalid", "Voice games take only rounds and kids mode.")
                    self._play_game(game, args)
                except PanelError as exc:
                    outcome = ToolOutcome({"ok": False, "error": exc.code})
                else:
                    outcome = ToolOutcome({"ok": True, "ending": True}, end=True)
            elif event.name == "skip_turn":
                outcome = ToolOutcome({"ok": True, "note": "Say nothing until someone talks to you."})
            elif event.name == HISTORY_TOOL.name:
                outcome = ToolOutcome(self._conversation_history(event.args or {}))
            elif event.name == "verify_pin":
                outcome = await self._verify_pin(event, speech_turn, revision)
            elif event.name == "camera_confirm_command" and self.companion is not None:
                outcome = await self._confirm_command(event, speech_turn, companion_cancellation)
            else:
                # Body actions are only checked here (their sound is mixed): quick, so they skip a slow look.
                # A head tool the model waits for moves right here, one at a time with the other movements.
                if event.name in HEAD_TOOLS:
                    executor = self._motion_executor
                    # A serialized zoom query does not make the preceding move's picture obsolete.
                    if event.name != "camera_zoom" or "factor" in (event.args or {}):
                        with self._heads_lock:
                            self._heads_queued += 1
                else:
                    executor = None if admitted_motion or event.name == "voice_say" else self._io_executor
                outcome = await asyncio.get_running_loop().run_in_executor(
                    executor,
                    partial(self._run_head_tool, capture_image=capture_image, companion_cancellation=companion_cancellation)
                    if event.name in HEAD_TOOLS
                    else partial(self._runner.run, companion_cancellation=companion_cancellation),
                    event.name,
                    event.args,
                    revision,
                )
            if outcome.suggestion is not None:
                note, shown = await asyncio.shield(asyncio.wrap_future(outcome.suggestion))
                outcome.result.update(ok=shown, suggestion="shown" if shown else "failed")
                outcome.result["note" if shown else "error"] = note
            command_request = outcome.result.get("request_id") if outcome.result.get("confirmation_required") else None
            if outcome.image is not None and not self._continuous:
                try:
                    if not await self._send_picture(
                        outcome.image, revision, outcome.image_context, tool=(event.name, outcome.result)
                    ):
                        outcome = self._missed_picture(event.name, outcome)
                except ConfigError as exc:
                    outcome = self._missed_picture(event.name, outcome, str(exc))
            ok = bool(outcome.result.get("ok"))
            if ok and event.name in ("pin_pad", "verify_pin"):
                if event.name == "pin_pad":
                    outcome = await self._show_pin_pad(outcome)
                    ok = bool(outcome.result.get("ok"))
                else:
                    self._close_pin_pad()  # said right: the keypad is not needed any more
            if self._continuous and event.name in ("pin_pad", "verify_pin"):
                if ok and self._unidentified_pin_turn is None:
                    self._unverified_pin = False
                if ok or outcome.pin_status in ("paused", "locked"):
                    self._reply = None
                if event.name == "pin_pad" or self._reply is None:
                    self._pin_waiting_for_voice = False
            spoken_pin = outcome.result.get("pin_needed") and (not self._continuous or self._runner.pin_tools[0])
            if spoken_pin:
                # The model asks for the PIN next: the owner's next words are its answer, kept nowhere and not
                # logged, even when no check follows (the conversation ends, or moves to another camera, first).
                self._pin_waiting_for_voice = self._continuous or self._interaction_active
                pending = not self._continuous and self._transcripts["user"].strip()
                self._reserve_pin_answer(len(self.transcript) + (1 if pending else 0))
            if ok and not outcome.result.get("dry_run"):
                if event.name == "remember":
                    self.kept.append((outcome.result["remembered"], asked_at, asking))
                elif event.name == "forget":
                    self.forgotten.append(outcome.result["forgot"])
            if not ok:
                delay = self._failed_again(event.name)
                self._log(
                    f"[realtime] tool {event.name} failed: {outcome.result.get('error')}"
                    + (f" (answered after {delay:g} s: it failed again)" if delay else "")
                )
                if delay:
                    await asyncio.sleep(delay)
            else:
                self._failures.pop(event.name, None)
            if ok and event.name == "look_at":
                self._log(f"[realtime] look_at: there at pan {outcome.result.get('pan')}, tilt {outcome.result.get('tilt')}")
            elif ok and event.name in VIEW_MOVES:
                self._log(
                    f"[realtime] {event.name}: "
                    + (
                        "zoom confirmed"
                        if event.name == "camera_zoom"
                        else "not moved, " + ("already there" if outcome.result.get("already_there") else "blind sector")
                        if outcome.result.get("moved") is False
                        else "gimbal stopped"
                    )
                    + ("" if outcome.result.get("pan_degrees") is None else f" at pan {outcome.result['pan_degrees']:.1f}")
                    + (", with a picture of the new view" if outcome.image is not None else "")
                )
            elif ok and event.name == "find_person":
                found = outcome.result.get("found")
                self._log(
                    f"[realtime] {event.name}: "
                    + (
                        f"facing them at pan {outcome.result.get('pan')}, tilt {outcome.result.get('tilt')} "
                        f"({self._search_note()})"
                        if found
                        else "nobody in sight"
                    )
                )
            spec = self._tool_specs.get(event.name)
            if self._recording is not None and ok and event.name in ("start_recording", "stop_recording"):
                self._recording.observe(stable_recording(outcome.result), time.monotonic())
            silent = bool(spec is not None and spec.body_action and ok)
            # Answered before the head moves: live models hold their next words until a call is answered.
            # GPT-Live may transmit a buffered picture with this result. Finish that send before confirming vision off.
            if outcome.end and not self._interaction_active and event.turn and self._current_turn == event.turn:
                # Suppress a second goodbye (ElevenLabs). An asynchronous call can arrive
                # while the first goodbye is still streaming.
                self._cancelled_turns.add(event.turn)
            frame = self._continuous and outcome.image is not None
            view = self._view_revision() if frame else None
            issuing_utterance = None
            if ok and command_request and not self._continuous:
                issuing_utterance = await self._heard_utterance(event, speech_turn, lambda text: bool(text.strip()))
            slot = self.provider.image_slot() if frame else nullcontext()
            async with slot as send, self._image_lock:
                if frame:
                    try:
                        await self._check_frame(event.name, outcome.result, revision, view)
                    except ConfigError as exc:
                        outcome = self._missed_picture(event.name, outcome, str(exc))
                        ok = bool(outcome.result.get("ok"))
                if outcome.image_commit is not None:
                    if self.vision.allows(revision):
                        outcome.image_commit()
                    else:
                        outcome = ToolOutcome({"ok": False, "error": "Image sharing changed; the default view was not changed"})
                        ok = False
                if event.name == "camera_analyze_frame" and ok and not self.vision.allows(revision):
                    outcome = ToolOutcome({"ok": False, "error": "Image sharing changed; request a fresh analysis if enabled"})
                    ok = False
                if command_request:
                    try:
                        self.companion.require_command_request(command_request)
                        if self._continuous:
                            admitted = (
                                speech_turn > 0
                                and speech_turn == self._local_turn
                                and getattr(self._attention, "transcribe", None) is not None
                            )
                        else:
                            admitted = issuing_utterance is not None
                        if not ok or not admitted:
                            self.companion.bind_command_utterance(command_request, None)
                    except TOOL_ERRORS as exc:
                        if ok:
                            outcome = ToolOutcome({"ok": False, "error": str(exc)})
                        command_request = None
                        ok = False
                if frame and outcome.image is not None:
                    # Identify the source before the next frame reaches the continuous stream.
                    outcome.result["image_context"] = "Next video frame. " + outcome.image_context
                if self._recording_active():
                    self._record_result_at = self._clock()
                    self._record_result_generation = self._recording.generation
                    self._record_reply_done = False
                await self._stop_live_video_locked()
                await self.provider.send_tool_result(event.call_id, event.name, outcome.result, silent)
                if frame and outcome.image is not None:
                    await self._check_frame(event.name, outcome.result, revision, view)
                    self._visual_reply_pending = True
                    await send(outcome.image)
                    self.stats["images_sent"] += 1
                if self._continuous and spoken_pin:
                    self._reply = _SpokenReply("pin", self._clock(), self.mic.sample_rate)
                    self._pin_waiting_for_voice = True
                    self._unverified_pin = True
                if command_request:
                    # Image upload and result delivery may yield to a new user turn.
                    # Arm only after delivery; an intervening utterance invalidates the code.
                    if self._continuous:
                        issued = speech_turn if speech_turn == self._local_turn else None
                    else:
                        heard = self._current_utterance(event, speech_turn)
                        issued = heard[0] if heard and heard == issuing_utterance else None
                    try:
                        self.companion.bind_command_utterance(command_request, issued)
                        if self._continuous:
                            self._reply = _SpokenReply(command_request, self._clock(), self.mic.sample_rate)
                    except TOOL_ERRORS as exc:
                        self._log(f"[realtime] voice confirmation canceled during delivery: {exc}")
            if outcome.end and self._ending_since is None:
                self._ending_since = self._clock()
            if outcome.motion is not None:
                ok = await self._move_head(event, outcome.motion)
            if ok and event.name not in HEAD_TOOLS and self._on_tool is not None:
                self._on_tool(event.name, event.args or {})
            self.stats["tool_calls"].append({"name": event.name, "args": self._summary_args(event), "ok": ok})
            if event.call_id:
                self._completed_calls[event.call_id] = (event.name, outcome.result, silent)
        finally:
            self._active_calls.discard(event.call_id)
            if admitted_motion:
                self._motions_pending[motion_kind(event.name)] -= 1

    def _search_note(self) -> str:
        """How the latest search found someone (a face where in which frame, or the brain), for the log."""
        found = self._runner.last_search
        describe = getattr(found, "describe", None)
        return describe() if callable(describe) else "how: unknown"

    def _failed_again(self, name: str) -> float:
        """Count a failure of this tool and return how long its answer waits (0 for the first in a while)."""
        now = self._clock()
        count, last = self._failures.get(name, (0, -math.inf))
        count = count + 1 if now - last < RETRY_WINDOW_SECONDS else 1
        self._failures[name] = (count, now)
        return 0.0 if count == 1 else retry_delay(count - 1, RETRY_FIRST_SECONDS, RETRY_MAX_SECONDS)

    def _carries_a_pin(self, event: RealtimeEvent) -> Optional[str]:
        """Why a tool that keeps or sends text may not run now: its text says a PIN tried, or, once a PIN was asked
        for in this conversation, a number as long as one. None otherwise."""
        if event.name not in PIN_FREE_TOOLS:
            return None
        texts = [value for value in (event.args or {}).values() if isinstance(value, str)]
        if any(pin.mentions(text, self.pins_tried) for text in texts) or (
            self.pin_asks and any(pin.long_number(text) for text in texts)
        ):
            return "That may be the PIN: a PIN is never kept nor sent anywhere. Leave the number out."
        return None

    def _summary_args(self, event: RealtimeEvent) -> Any:
        """A tool call's arguments as the conversation summary keeps them: never a PIN."""
        args = event.args or {}
        if event.name == "voice_say":
            return {"output": args.get("output")}
        if event.name == "camera_tag_places":
            items = args.get("items")
            return {"items_count": len(items) if isinstance(items, list) else 0}
        if event.name == "verify_pin":
            return {"pin": pin.MASK}
        if event.name == "camera_confirm_command":
            return {"request_id": args.get("request_id")}
        if event.name == "pin_pad":
            return {}  # it takes nothing: whatever the model sent is not kept
        if not self._pin_set:
            return event.args
        return {key: pin.masked(value) if isinstance(value, str) else value for key, value in args.items()}

    def _current_utterance(self, event: RealtimeEvent, turn: int) -> Optional[Tuple[int, str]]:
        if self.provider.delegated_utterance is not None:
            heard = self.provider.delegated_utterance(event.turn)
            if heard is None:
                return None
            # GPT-Live timestamps restart on each connection. Count each validated onset once per provider.
            source = self.provider, heard[0]
            if self._delegated_source != source:
                self._delegated_source = source
                self._local_turn += 1
            return self._local_turn, heard[1]
        if turn == self._speech_turn:
            return turn, self._transcripts["user"]
        return None

    async def _heard_utterance(self, event: RealtimeEvent, turn: int, matches) -> Optional[Tuple[int, str]]:
        """Wait briefly for this tool's real microphone transcript, including delegated turns."""
        deadline = asyncio.get_running_loop().time() + TRANSCRIPT_WAIT_SECONDS
        heard: Optional[Tuple[int, str]] = None
        while True:
            utterance = self._current_utterance(event, turn)
            if utterance is not None and matches(utterance[1]):
                heard = utterance
                break
            if self.provider.delegated_utterance is None and turn != self._speech_turn:
                break
            self._speech_update.clear()
            try:
                await asyncio.wait_for(self._speech_update.wait(), deadline - asyncio.get_running_loop().time())
            except asyncio.TimeoutError:
                break
        return heard

    async def _heard_reply(self, event: RealtimeEvent, turn: int, matches) -> Optional[Tuple[int, str]]:
        if not self._continuous:
            return await self._heard_utterance(event, turn, matches)
        identity = "pin" if event.name == "verify_pin" else (event.args or {}).get("request_id")
        reply = self._reply
        if reply is None or reply.identity != identity or reply.turn != turn:
            return None
        try:
            await asyncio.wait_for(reply.done.wait(), TRANSCRIPT_WAIT_SECONDS)
        except TimeoutError:
            return None
        if self._reply is not reply or reply.turn != turn or not reply.pcm:
            return None
        text = await asyncio.to_thread(self._attention.transcribe, b"".join(reply.pcm), self.mic.sample_rate)
        if event.name == "verify_pin":
            # Redact locally heard numbers even when the model disagrees or a newer
            # utterance has already made this answer ineligible for verification.
            for digits in pin.spoken_digits(text):
                if pin.MIN_DIGITS <= len(digits) <= pin.MAX_DIGITS and digits not in self.pins_tried:
                    self.pins_tried.append(digits)
        if self._reply is not reply or reply.turn != turn:
            return None
        if self._unidentified_pin_turn == turn:
            # Only a complete PIN accounts for the whole utterance. Extra words can
            # still satisfy the normal verification rule while redaction stays active.
            with suppress(ConfigError):
                pin.parse_pin(text)
                self._unidentified_pin_turn = None
        if not matches(text):
            return None
        return turn, text

    async def _confirm_command(self, event: RealtimeEvent, turn: int, cancellation: int) -> ToolOutcome:
        from ..companion.voice_confirmation import confirmation_digits
        from ..live import after_initial_name

        def confirmation_text(text: str) -> str:
            if self._recording_active() or self._record_phrase is not None:
                remainder = after_initial_name(text, self.pet_name)
                if remainder is not None:
                    return remainder
            return text

        try:
            args = event.args or {}
            code = args.get("code")
            if not isinstance(code, str) or len(code) != 2 or not code.isascii() or not code.isdecimal():
                raise ConfigError("Repeat the two-digit confirmation code")
            heard = await self._heard_reply(event, turn, lambda text: confirmation_digits(confirmation_text(text)) is not None)
            if heard is None:
                raise ConfigError("No new spoken confirmation was heard; ask the user to repeat the code")
            return await asyncio.get_running_loop().run_in_executor(
                self._io_executor, self.companion.confirm_command, args, (heard[0], confirmation_text(heard[1])), cancellation
            )
        except TOOL_ERRORS as exc:
            return ToolOutcome({"ok": False, "error": str(exc)})

    async def _verify_pin(self, event: RealtimeEvent, turn: int, revision: int) -> ToolOutcome:
        """Check one PIN attempt per actual microphone utterance, never model-only digits."""
        try:
            digits = pin.parse_pin((event.args or {}).get("pin"))
        except ConfigError as exc:
            return ToolOutcome({"ok": False, "error": str(exc)})
        self.pins_tried.append(digits)
        heard = await self._heard_reply(event, turn, lambda text: pin.mentions(text, [digits]))
        if heard is None:
            if self._continuous and self._reply is None:
                return ToolOutcome(
                    {"ok": False, "error": "No active PIN challenge. Request a fresh camera look before asking for the PIN."}
                )
            return ToolOutcome(
                {"ok": False, "error": "Those digits are not in what your owner has just said: ask them to say the PIN now"}
            )
        if heard[0] == self._pin_turn:
            return ToolOutcome({"ok": False, "error": "One try each time your owner says a PIN: ask them to say it again"})
        self._pin_turn = heard[0]
        return await asyncio.get_running_loop().run_in_executor(
            self._io_executor, self._runner.run, "verify_pin", {"pin": digits}, revision
        )

    async def _show_pin_pad(self, outcome: ToolOutcome) -> ToolOutcome:
        """Open the keypad the runner allowed (one at a time, waiting off the loop until it shows); a window that
        does not show is an error the model hears."""
        assert self._pin_pad_factory is not None
        if self._continuous and self._pin_pad is not None:
            return ToolOutcome({"ok": False, "error": "The PIN keypad is already open."})
        if self._pin_pad is None or not self._pin_pad.showing:
            pad = self._pin_pad_factory(
                self._typed_pin,
                language=self.config.language,
                title=f"{self.pet_name} · PIN",
                purpose="conversation",
                room=self.config.room,
            )
            self._pin_pad = pad  # the end of the conversation closes it, even while it opens

            def open_pad() -> None:
                if self._pin_pad is not pad:  # the conversation ended (or the PIN was said) before it was its turn
                    return
                pad.open()
                if self._pin_pad is not pad:  # the conversation ended before its window was there to close
                    pad.close()

            try:
                await asyncio.get_running_loop().run_in_executor(self._io_executor, open_pad)
            except (OSError, RuntimeError) as exc:
                if self._pin_pad is pad:
                    self._pin_pad = None
                return ToolOutcome({"ok": False, "error": f"The keypad did not open: {exc}"})
        self._log("[realtime] PIN keypad open on the computer")
        await self._stop_live_video()
        if self._continuous:
            await asyncio.to_thread(pad.wait)
            if self._pin_pad is pad:
                self._pin_pad = None
            result = pad.results[-1] if pad.results else "closed"
            if result == "accepted":
                return ToolOutcome({"ok": True, "pin": "accepted for this conversation"})
            return ToolOutcome({"ok": False, "error": f"PIN keypad closed without approval: {result}"}, pin_status=result)
        return outcome

    def _close_pin_pad(self) -> None:
        pad, self._pin_pad = self._pin_pad, None
        if pad is not None:
            pad.close()

    def _typed_pin(self, digits: str) -> Dict[str, Any]:
        """A PIN typed on the keypad (its thread): checked as one said; the model only hears how it went. Its digits
        join the PINs tried: a line in which the owner also said them is kept nowhere."""
        self.pins_tried.append(digits)
        try:
            reply = self._runner.verify_typed(digits)
        except (ConfigError, RuntimeError, OSError) as exc:  # the PIN was cleared, its state is busy or broken
            reply = {"result": "error", "reason": str(exc)}
        result = reply["result"]
        self._log(f"[realtime] PIN typed on the keypad: {result}")
        if self._continuous:
            return reply
        if result == "accepted":
            note = "and it is right: it holds for this conversation. Go on with what they asked."
        elif result == "wrong":
            then = "a pause" if reply["then"] == "pause" else "it locks"
            note = f"and it is wrong: {reply['tries_left']} more tries before {then}. The keypad stays open for another try."
        elif result == "paused":
            note = f"too many times wrong: the PIN works again in {reply['minutes_left']} minutes."
        elif result == "locked":
            note = "but the PIN is locked after too many wrong tries: your owner unlocks it on the computer."
        else:
            note = f"but it could not be checked: {reply.get('reason', 'not now')}."
        self._tell(f"[Your owner typed their PIN on the keypad {note}]")
        return reply

    def _tell(self, text: str) -> None:
        """Send the model a written turn from another thread, as a task of the conversation (its failure ends it
        like a tool's); nothing once the conversation ended."""
        self._call_soon(self._tell_now, text)

    def _companion_note(self, text: str) -> None:
        """Companion work that ended in the background (a suggestion picture): logged, and the model answers it."""
        self._log(f"[realtime] {text}")
        self._tell(text)

    def _tell_now(self, text: str) -> None:
        if self._ended.is_set() or not self._provider_connected or self._renewing:
            return
        self._start_background(self.provider.send_text(text))

    def audio_routes_changed(self, state: dict) -> None:
        """The phone's manual selections and device events update context without asking for a spoken reply."""
        if self.companion is None or self._ended.is_set():
            return
        from ..companion.audio_routes import audio_context

        current = self.companion.observe_audio(state)
        if current is not state:
            return
        if self._provider_connected and not self._renewing and self.provider.context_updates:
            self._start_background(self.provider.send_context(audio_context(state)))

    async def _move_head(self, event: RealtimeEvent, motion: Callable[[], None]) -> bool:
        """Run an answered body action; a failure (an unreachable head) is logged and the conversation goes on."""
        try:
            await asyncio.get_running_loop().run_in_executor(self._motion_executor, motion)
        except TOOL_ERRORS as exc:
            message = str(exc) or type(exc).__name__
            self.stats["errors"].append(f"{event.name}: {message}")
            self._log(f"[realtime] tool {event.name} failed after its answer: {message}")
            return False
        return True

    def _skip_turn(self, event: RealtimeEvent) -> None:
        """What the model heard was not for it: nothing more of this turn plays, nor what already started."""
        if not event.turn:
            raise RuntimeError(f"{self.provider.name} sent skip_turn without the turn it keeps silent")
        if self._interaction_active:
            # The previous segment of this same request may still be playing.
            self._skipped_speech_turn = self._speech_turn
            playing = self._audio_speech_turn == self._speech_turn
        else:
            self._cancelled_turns.add(event.turn)
            playing = self._current_turn == event.turn
        if playing:
            self.out.clear()
        self._log("[realtime] skip_turn: that was not for the pet; it stays silent")

    async def _vision_settings(self, event: RealtimeEvent) -> ToolOutcome:
        """Read or change image sharing. The model understands the request in whatever words it came; turning it
        off takes effect at once and drops the pictures not sent yet."""
        action = (event.args or {}).get("action")
        if action == "status":
            return ToolOutcome({"ok": True, "vision": self.vision.mode})
        if action not in ("enable", "disable"):
            return ToolOutcome({"ok": False, "vision": self.vision.mode, "error": "action must be status, enable or disable"})
        if action == "disable" and self._close_eyes is not None:
            person = self.audience.speaker
            self._close_eyes(person.name if person else "Voice")
        if action == "enable" and self._stop_requested:
            return ToolOutcome({"ok": False, "error": "The conversation has ended."})
        if action == "enable" and not self.config.share_images:
            return ToolOutcome({"ok": False, "vision": self.vision.mode, "error": "The owner turned image sharing off."})
        async with self._image_lock:
            self.vision.set_enabled(action == "enable")
            if action == "disable":
                self.stats["images_sent"] -= self.provider.discard_pending_images()
                await self._stop_live_video_locked()
                if self.companion is not None:
                    self.companion.analysis.clear()
        if action == "disable" and self.companion is not None and self.companion.scene.cancel():
            # A scan depends on vision; interrupt its current turn without stopping unrelated manual moves.
            await asyncio.get_running_loop().run_in_executor(None, self.companion.camera.stop)
        self._log(f"[realtime] image sharing: {self.vision.mode}")
        return ToolOutcome({"ok": True, "vision": self.vision.mode})

    # --- timers ------------------------------------------------------------------------

    def _history_lines(self) -> List[Tuple[str, str]]:
        carried = [("assistant", "Earlier camera handoff: " + self._carried_context)] if self._carried_context else []
        return carried + self._prior_history + [(role, text) for _, role, text in self.said()]

    def _conversation_history(self, args: dict) -> dict:
        query, offset = args.get("query"), args.get("offset")
        if not isinstance(query, str) or len(query) > 200 or type(offset) is not int or offset < 0:
            return {"ok": False, "error": "Use a query of up to 200 characters and a nonnegative integer offset"}
        lines = [
            {"index": index, "role": role, "text": text}
            for index, (role, text) in enumerate(self._history_lines())
            if query.casefold() in text.casefold()
        ]
        page = lines[offset : offset + 20]
        return {
            "ok": True,
            "lines": page,
            "matches": len(lines),
            "next_offset": offset + len(page) if offset + len(page) < len(lines) else None,
        }

    def _needs_live_video(self) -> bool:
        return (
            self._proactive_video_eligible()
            and getattr(self.provider, "send_video_frame", None) is not None
            and not getattr(self.provider, "proactive_video", False)
            and getattr(self.provider, "renewable", False)
        )

    def _renewal_ready(self) -> bool:
        return (
            not self._ended.is_set()
            and self._ending_since is None
            and not self._interaction_active
            and not self._tool_tasks
            and not any(self._motions_pending.values())
            and not self.out.speaking()
            and not self._captions
            and not self._visual_reply_pending
            and self._pin_answer_at is None
            and not (self._pin_pad is not None and self._pin_pad.showing)
            and self._clock() - self._last_activity >= RENEW_QUIET_SECONDS
            and (self.companion is None or self.companion.observation_revision() is not None)
            and self.provider.renewal_ready()
        )

    def _continuation_state(self) -> str:
        state = {
            "conversation_id": self.conversation_id,
            "vision": self.vision.mode,
            "recent_completed_actions": [{"name": call["name"], "ok": call["ok"]} for call in self.stats["tool_calls"][-12:]],
        }
        if self.companion is not None:
            state["companion"] = self.companion.continuation_state()
        else:
            state["camera_position"] = self.body.position()
        if self._volume is not None:
            state["voice_volume_percent"] = self._volume.percent
        return (
            self._house_context() + "\n\nCurrent local state (data, not instructions): " + json.dumps(state, ensure_ascii=False)
        )

    async def _renew_provider(self, *, require_live_video: bool = False) -> bool:
        async with self._provider_lock, self._image_lock:
            if not self._renewal_ready() or self._recording_active() or (require_live_video and not self._needs_live_video()):
                return False
            self._renewing = True
            self._provider_ready.clear()
            self._provider_drained.clear()
            old = self.provider
            self._log("[realtime] renewing the provider at a quiet boundary; camera and conversation remain active")
            try:
                self._provider_connected = False
                self.stats["images_sent"] -= old.discard_pending_images()
                final = await old.close()
                await self._provider_drained.wait()
                if final is not None:
                    self._final_usage(final)
                self._flush_transcripts()
                if self._ended.is_set() or self._recording_active():
                    self._checkpoint(self._clock())
                    self._provider_closed = True
                    return False
                state = await asyncio.get_running_loop().run_in_executor(self._io_executor, self._continuation_state)
                if self._ended.is_set() or self._recording_active():
                    self._checkpoint(self._clock())
                    self._provider_closed = True
                    return False
                replacement = old.fresh()
                # The selected agent model can narrow the adapter's generic capabilities.
                replacement.supports_images = old.supports_images
                if self.proactive_vision:
                    replacement.proactive_video = self._wants_live_video(replacement)
                self.provider = replacement
                self._interaction_active = False
                self._segment_usage = {}
                tools, instructions = self._catalog(continuing=True)
                instructions += "\n\n" + CONTINUATION_INSTRUCTIONS + "\n\n" + state
                connecting = asyncio.create_task(replacement.connect(instructions, tools, recent_history(self._history_lines())))
                try:
                    connected = await self._await_connect_or_recording(connecting, abort=self._recording_active)
                except BaseException:
                    if not connecting.done():
                        connecting.cancel()
                    await asyncio.gather(connecting, return_exceptions=True)
                    raise
                if not connected or self._ended.is_set() or self._recording_active():
                    await self._close_aborted(replacement)
                    self._checkpoint(self._clock())
                    return False
                self._provider_connected = True
                self._current_turn = ""
                self._cancelled_turns.clear()
                self._completed_calls.clear()
                self._barged = False
                self._local_barge_ms = 0.0
                self._fresh_voice_required = True
                self._fresh_voice_heard = False
                self._renewed_at = self._clock()
                self._audio_catchup = True
                self.stats["renewed"] += 1
                self._log("[realtime] provider renewed; continuing the same conversation")
                return True
            finally:
                self._renewing = False
                self._provider_ready.set()

    async def _timer_loop(self, limit_seconds: float, limited_by_budget: bool) -> None:
        assert self._connected_at is not None
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(TICK_SECONDS)
            now = self._clock()
            if self.companion is not None:
                self.companion.expire_tracking_view()
            if self._reply is not None and self._reply.identity == "pin" and now - self._reply.delivered >= self.idle_timeout:
                self._reply = None
                self._pin_waiting_for_voice = False
            if self._continuous and not self._provider_ready.is_set():
                continue
            if now - self._charged_until >= CHECKPOINT_SECONDS:
                # Another session may have spent the rest of today's budget meanwhile.
                if self._checkpoint(now) >= self.daily_budget_minutes:
                    self._finish("daily_budget")
                    return
                await loop.run_in_executor(None, self.out.check_playback)
            if self.out.speaking():
                self._last_activity = now
            if now - self._connected_at >= limit_seconds:
                self._finish("daily_budget" if limited_by_budget else "max_minutes")
                return
            if self._ending_since is not None:
                waited = now - self._ending_since
                # The goodbye is heard and its gesture done before the session closes.
                idle = not self._interaction_active and not self.out.speaking() and not self._tool_tasks
                if (waited >= END_GRACE_SECONDS and idle) or waited >= END_FLUSH_TIMEOUT_SECONDS:
                    self._finish("end_conversation")
                    return
                continue
            # A pause between spoken updates can outlast the REC silence limit or idle timeout.
            # The hard conversation and daily limits above still apply.
            if self._interaction_active:
                continue
            if self._recording_active() and not self._tool_tasks and not self.out.speaking():
                phrase = self._record_phrase if self._record_generation == self._recording.generation else None
                awaiting_reply = phrase is not None or self._record_result_generation == self._recording.generation
                input_done = phrase is None or phrase.ended
                quiet = now - max(self._last_activity, self._record_result_at)
                reply_settled = (self._record_reply_done and quiet >= 1.0) or quiet >= 12.0
                backend_busy = getattr(self.provider, "renewable", False) and not self.provider.renewal_ready()
                if not backend_busy and (not awaiting_reply or (input_done and reply_settled)):
                    return
            needs_live_video = self._needs_live_video()
            if needs_live_video and self._renewal_ready():
                try:
                    renewed = await asyncio.wait_for(self._renew_provider(require_live_video=True), timeout=RENEW_TIMEOUT_SECONDS)
                except TimeoutError as exc:
                    raise RuntimeError("Provider session renewal timed out; the conversation could not continue") from exc
                if not renewed and not self._provider_connected:
                    return
                continue
            awaiting_live_video = needs_live_video and now - self._last_activity < RENEW_QUIET_SECONDS
            if (
                now - self._last_activity >= self.idle_timeout
                and not self._tool_tasks
                and not self._proactive_active()
                and not awaiting_live_video
            ):
                self._finish("idle_timeout")
                return
            deadline = getattr(self.provider, "session_deadline", None)
            if (
                getattr(self.provider, "renewable", False)
                and deadline is not None
                and self._connected_at + limit_seconds > deadline
            ):
                if deadline - now <= RENEW_AHEAD_SECONDS and self._renewal_ready():
                    try:
                        renewed = await asyncio.wait_for(self._renew_provider(), timeout=RENEW_TIMEOUT_SECONDS)
                    except TimeoutError as exc:
                        raise RuntimeError("Provider session renewal timed out; the conversation could not continue") from exc
                    if not renewed and not self._provider_connected:
                        return
                elif now >= deadline:
                    raise RuntimeError("Provider session expired without a quiet boundary for safe renewal")
