"""The always-on pet: senses -> events -> mood -> at most one rule -> body actions. No LLM in the loop.

One event-loop thread owns every decision: it pulls events from the senses, updates
the mood and sensed conditions, and asks the arbiter for at most one rule. The rule's
steps run in a worker thread so sensing never stops; a higher-priority rule preempts
the running one between steps. Randomness comes from one seeded random.Random, used
only by the loop thread, so a seeded run with the same input makes the same choices.

States: idle, attentive (someone is around; back to idle after a quiet spell),
sleeping (only rules listing "sleeping" fire) and paused (another controller such as
a game or a conversation owns the body; see pause()/resume()).

Limits enforced here, not in the rules: at most OPTICNERVE_PET_MAX_MOVES_PER_HOUR gesture
steps per rolling hour (sounds still play; idle life may use only part of the budget so
responses keep some moves), and during OPTICNERVE_QUIET_HOURS no sounds, no ambient rules and
a preference for sleeping. With privacy sleep, the camera's privacy mode is switched on
while the pet sleeps inside quiet hours; privacy mode stops the camera's video AND
audio, so then only the end of quiet hours (a timer) or an explicit "pet-wake" can
wake it. Daytime naps never use privacy mode: nothing could wake the pet from them.
"""

from __future__ import annotations

import json
import math
import os
import queue
import random
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

from .. import paths
from ..config import Config
from ..errors import ConfigError
from ..expressions import resolve_emotion
from ..launcher import cli_name
from ..memory import owner_name
from ..personas import active_persona, pet_name
from ..proc import computer_time
from ..security import sanitize
from .mood import Mood
from .rules import CONDITIONS, POSTURE_GESTURES, TICK, Arbiter, Rule, RuleSet, Situation, Step, time_in_window
from .senses import Emit, Event, SelfGate, SenseThread, run_audio, run_vision

TICK_SECONDS = 1.0
MOOD_LOG_SECONDS = 60.0
ATTENTIVE_SECONDS = 90.0
MOTION_WINDOW_SECONDS = 3600.0
MOTION_ENERGY_COST = 0.01
# Idle life may spend at most this share of the hourly motion budget.
AMBIENT_MOTION_SHARE = 2.0 / 3.0
PERFORM_KINDS = ("ambient", "responsive", "survey")
SPEAKER_DRAIN_SECONDS = 30.0
PRIVACY_RESUME_SECONDS = 3.0
WORKER_JOIN_SECONDS = 30.0
WAKE_PICKUP_SECONDS = 5.0
SOCIAL_EVENTS = {"person_arrived", "face_close", "voice_activity", "motion_start", "lens_blocked"}
VERBOSE_ONLY_RECORDS = {"event", "mood", "skip", "suppressed"}
WAKE_REQUEST_FILE = "pet-wake.request"
STATE_FILE = "state.json"
CONDITION_EVENTS = {
    event: (condition, value) for condition, pair in CONDITIONS.items() for event, value in zip(pair, (True, False))
}
# Used when an explicit wake request finds no wake rule ready (disabled or cooling down).
INTERNAL_WAKE = Rule(
    name="internal-wake",
    on=("wake_request",),
    actions=(Step("wake", True), Step("gesture", "wake-up")),
    states=("sleeping",),
    priority=100,
)

Log = Callable[[Dict[str, Any]], None]
Clock = Callable[[], float]
WallClock = Callable[[], datetime]


_print_lock = threading.Lock()


def print_jsonl(record: Dict[str, Any]) -> None:
    """One JSON object per line on stdout; lines from different threads never interleave."""
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    with _print_lock:
        sys.stdout.write(line)
        sys.stdout.flush()


class MotionBudget:
    """At most ``limit`` motion steps in any rolling window."""

    def __init__(self, limit: int, window: float = MOTION_WINDOW_SECONDS):
        if limit < 0:
            raise ConfigError(f"OPTICNERVE_PET_MAX_MOVES_PER_HOUR must be >= 0; got {limit}")
        self.limit = limit
        self.window = window
        self._moves: Deque[float] = deque()

    def used(self, now: float) -> int:
        while self._moves and now - self._moves[0] >= self.window:
            self._moves.popleft()
        return len(self._moves)

    def take(self, now: float, limit: Optional[int] = None) -> bool:
        """Spend one move unless ``limit`` (default: the whole budget) moves were already made in the window."""
        if self.used(now) >= self._cap(limit):
            return False
        self._moves.append(now)
        return True

    def left(self, now: float, limit: Optional[int] = None) -> Tuple[int, Optional[float]]:
        """How many moves ``limit`` (default: the whole budget) still allows in the window and, when none, the
        seconds until the oldest one counted leaves it (None for a budget of 0: never)."""
        cap, used = self._cap(limit), self.used(now)
        if used < cap:
            return cap - used, None
        if cap == 0:
            return 0, None
        # The elapsed time first: equal clock readings then give exactly the window, not a float past it.
        return 0, self.window - (now - self._moves[used - cap])

    def _cap(self, limit: Optional[int]) -> int:
        return self.limit if limit is None else min(limit, self.limit)


class StreamInput:
    """One sense fed from a stream. ``close_stream`` makes the stream engine-owned, so privacy
    sleep can release it (the camera stops streaming) and open a fresh one after waking."""

    def __init__(
        self,
        name: str,
        sense: Any,
        gate: SelfGate,
        open_stream: Callable[[], Any],
        close_stream: Optional[Callable[[Any], None]] = None,
    ):
        if name not in ("vision", "audio"):
            raise ConfigError(f"Unknown sense input: {name}")
        self.name = name
        self.sense = sense
        self._gate = gate
        self._open = open_stream
        self._close = close_stream
        self._stream: Any = None

    @property
    def owns_stream(self) -> bool:
        return self._close is not None

    def run(self, stop: threading.Event, emit: Emit) -> str:
        if self._stream is None:
            self._stream = self._open()
        loop = run_vision if self.name == "vision" else run_audio
        return loop(self.sense, self._stream, self._gate, emit, stop)

    def release(self) -> None:
        self.sense.reset_baseline()
        if self._close is not None and self._stream is not None:
            stream, self._stream = self._stream, None
            self._close(stream)


@dataclass
class _Behavior:
    rule: Rule
    trigger: str
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    outcome: Optional[Dict[str, Any]] = None
    results: List[Dict[str, Any]] = field(default_factory=list)
    # Called on the worker thread after each step with its index; False ends the behavior ("aborted").
    after_step: Optional[Callable[[int], bool]] = None

    @property
    def priority(self) -> int:
        return self.rule.priority

    def finish(self, outcome: Dict[str, Any]) -> None:
        if self.outcome is None:
            self.outcome = outcome
        self.finished.set()

    def wait(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The outcome with every step's result once the behavior ended; None on timeout."""
        if not self.finished.wait(timeout):
            return None
        return {**(self.outcome or {}), "steps": list(self.results)}


def run_ignoring_ctrl_c(target: Callable[[], None], name: str) -> None:
    """Run ``target`` to its end in a thread of its own; Ctrl-C meanwhile is dropped.

    Only the main thread ever gets KeyboardInterrupt, so the target itself cannot be cut short.
    The caller waits on an Event, never on Thread.join() (before Python 3.13, a Ctrl-C inside
    join() marks the still-running thread as stopped), and the SIGINT handler is never switched:
    switching it to SIG_IGN and back around the shutdown crashed CPython 3.12 on Windows (access
    violations, corrupt bytecode) in repeated test runs. Errors from ``target`` are raised here."""
    done = threading.Event()
    errors: List[BaseException] = []

    def run() -> None:
        try:
            target()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=run, name=name)
    while True:
        try:
            if thread.ident is None:
                thread.start()
            done.wait()
            break
        except KeyboardInterrupt:
            continue
    if errors:
        raise errors[0]


def wait_for_speaker(body: Any, timeout: float = SPEAKER_DRAIN_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while body.speaking():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"The speaker was still busy after {timeout:g}s")
        time.sleep(0.05)


def fill_say_text(text: str, pet: str) -> Optional[str]:
    """Say text with {pet} and {owner} filled in; None when it needs an owner nobody enrolled."""
    if "{owner}" in text:
        owner = owner_name()
        if not owner:
            return None
        text = text.replace("{owner}", owner)
    return text.replace("{pet}", pet)


def check_native_privacy(config: Config) -> None:
    """Fail at startup, not at bedtime, when privacy mode cannot be switched: one read-only native
    login (a single attempt, see tapo_native) catches a wrong password or auth mode and a disabled
    Third-Party Compatibility."""
    from ..tapo_native import native_credentials, native_get_privacy

    config.require_camera()
    native_credentials(config, config.native_auth)
    native_get_privacy(config, config.native_auth)


def check_speech_ready(config: Config, rules: RuleSet, pet: str) -> None:
    """With OPTICNERVE_SPEECH=voice, fail at startup rather than in the middle of a greeting: every phrase
    the rules use must be pre-rendered, and every say line is rendered now (one TTS call per new
    line, then cached). A say line that changes while the pet runs (a new owner name) is
    rendered once, on first use."""
    if config.speech != "voice":
        return
    from ..phrases import phrase_is_cached
    from ..voice import speech_audio

    used = {step.value for rule in rules.rules for step in rule.actions if step.action == "phrase"}
    used |= {step.value for steps in rules.sequences.values() for step in steps if step.action == "phrase"}
    missing = sorted(name for name in used if not phrase_is_cached(config, name))
    if missing:
        raise ConfigError(f"Phrases not cached for this voice: {', '.join(missing)}. Run: {cli_name()} phrase-build")
    for text in sorted({step.value for rule in rules.rules for step in rule.actions if step.action == "say"}):
        line = fill_say_text(text, pet)
        if line is not None:
            speech_audio(config, line)


class PetEngine:
    """The behavior engine. run() drives it until stopped; tests and controllers may instead call
    handle()/tick() themselves, and must then close() it (the worker thread runs until then).
    inject(), wake(), pause(), resume() and stop() are safe from any thread."""

    def __init__(
        self,
        config: Config,
        body: Any,
        rules: RuleSet,
        *,
        seed: Optional[int] = None,
        clock: Clock = time.monotonic,
        wall_clock: Optional[WallClock] = None,
        senses: Sequence[StreamInput] = (),
        privacy_sleep: bool = False,
        set_privacy: Optional[Callable[[bool], Any]] = None,
        log: Log = print_jsonl,
        verbose: bool = True,
        time_scale: float = 1.0,
        tick_seconds: float = TICK_SECONDS,
        wake_request_file: Optional[Path] = None,
        on_event: Optional[Callable[[Event], None]] = None,
        mode: Optional[Callable[[], str]] = None,
        watch_rules: Optional[RuleSet] = None,
    ):
        if time_scale < 0:
            raise ConfigError(f"time_scale must be >= 0; got {time_scale}")
        if tick_seconds <= 0:
            raise ConfigError(f"tick_seconds must be > 0; got {tick_seconds}")
        if privacy_sleep:
            if config.quiet_hours is None:
                raise ConfigError(
                    "Privacy sleep needs OPTICNERVE_QUIET_HOURS (e.g. 23:00-08:00): privacy mode stops the camera's video and "
                    "audio, so only the end of quiet hours (or pet-wake) can wake the pet"
                )
            not_owned = [sense.name for sense in senses if not sense.owns_stream]
            if not_owned:
                raise ConfigError(f"Privacy sleep needs senses that own their streams; shared: {', '.join(not_owned)}")
            if set_privacy is None:
                check_native_privacy(config)
        self._pet_name = pet_name(config, active_persona(config))
        # A muted body ('live --mute') says nothing: nothing to have rendered.
        if not getattr(body, "muted", False):
            check_speech_ready(config, rules, self._pet_name)
        self.config = config
        self.body = body
        self.rules = rules
        self.seed = seed
        self._clock = clock
        self._wall_clock = wall_clock or config.now
        self._senses = list(senses)
        self._privacy_sleep = privacy_sleep
        self._set_privacy = set_privacy or self._native_privacy
        self._log_fn = log
        self._verbose = verbose
        self._time_scale = time_scale
        self._tick_seconds = tick_seconds
        self._wake_request_file = wake_request_file
        self._on_event = on_event
        self._rng = random.Random(seed)
        self._cond = threading.Condition()
        self._privacy_lock = threading.Lock()
        self._events: "queue.Queue[Optional[Event]]" = queue.Queue()
        now = clock()
        self._started_at = now
        self._state = "idle"
        self._state_since = now
        self._paused_from: Optional[str] = None
        self._last_resume = float("-inf")
        self._conditions: Dict[str, bool] = {name: False for name in CONDITIONS}
        self._condition_since: Dict[str, float] = {name: now for name in CONDITIONS}
        self._mood = Mood(now)
        self._arbiter = Arbiter(rules.rules, self._rng)
        self._arbiter.arm_initial(now)
        self._watch_arbiter = Arbiter(watch_rules.rules, self._rng) if watch_rules else self._arbiter
        if watch_rules:
            self._watch_arbiter.arm_initial(now)
        self._mode = mode
        self._steered = False
        self._budget = MotionBudget(config.pet_max_moves_per_hour)
        self._last_social = now
        self._last_mood_log = now
        self._current: Optional[_Behavior] = None
        self._next: Optional[_Behavior] = None
        self._worker: Optional[threading.Thread] = None
        self._closing = False
        self._closed = False
        self._started = False
        self._stop_requested = threading.Event()
        self._stop_signal: Optional[str] = None
        self._fatal: Optional[BaseException] = None
        self._fatal_raised = False
        self._sense_threads: List[SenseThread] = []
        self._ended_senses: set = set()
        self._head_down = False
        self._privacy_on = False
        self._event_counts: Counter = Counter()
        self._behavior_counts: Counter = Counter()

    # ------------------------------------------------------------------ public API

    @property
    def state(self) -> str:
        with self._cond:
            return self._state

    def unpaused_since(self, start: float) -> bool:
        """Whether a buffered sound clip lies entirely outside a conversation."""
        with self._cond:
            return self._state != "paused" and self._last_resume <= start

    @property
    def privacy_on(self) -> bool:
        return self._privacy_on

    @property
    def head_down(self) -> bool:
        return self._head_down

    def mood(self) -> Dict[str, float]:
        with self._cond:
            return self._mood.snapshot()

    def conditions(self) -> Dict[str, bool]:
        with self._cond:
            return dict(self._conditions)

    def moves_last_hour(self) -> int:
        with self._cond:
            return self._budget.used(self._clock())

    def moves_left(self, kind: str = "ambient") -> Tuple[int, Optional[float]]:
        """How many head moves a behavior of ``kind`` ("ambient" or "responsive", as perform() takes it) may
        still make in the rolling hour and, when none, the seconds until it may again (None: never)."""
        if kind not in ("ambient", "responsive"):
            raise ValueError(f"moves_left counts 'ambient' or 'responsive' moves; got {kind!r}")
        with self._cond:
            return self._budget.left(self._clock(), self._motion_limit(kind))

    def inject(self, event: Event) -> None:
        """Queue an event for the loop thread (senses and other controllers call this from any thread)."""
        self._events.put(event)

    def wake(self) -> None:
        """Ask the pet to wake up, even from privacy sleep or during quiet hours."""
        self.inject(Event("wake_request", self._clock(), {"source": "api"}))

    def stop(self) -> None:
        self._stop_requested.set()
        self._events.put(None)

    def stop_from_signal(self, name: str) -> None:
        """stop() for a signal handler: only a plain assignment, since taking a lock the interrupted
        main thread may hold would deadlock it. The loop notices within one tick and closes normally."""
        self._stop_signal = name

    def pause(self, timeout: float = WORKER_JOIN_SECONDS, *, on_paused: Optional[Callable[[], None]] = None) -> None:
        """Hand the body to another controller (a game, a conversation): stop the running behavior
        after its current step, leave privacy mode, raise a sleeping head and fire no rules until
        resume(). Senses keep updating conditions and mood. A sleeping pet resumes awake.
        ``on_paused`` runs after canceling ambient behavior but before waiting for the motor, so a
        conversation can acknowledge its name through the speaker without waiting for a long turn."""
        with self._cond:
            if self._state == "paused":
                raise RuntimeError("The pet engine is already paused")
            self._paused_from = "idle" if self._state == "sleeping" else self._state
            self._set_state_locked("paused", "pause")
            self._cancel_locked()
        if on_paused is not None:
            on_paused()
        with self._cond:
            idle = self._cond.wait_for(lambda: self._current is None and self._next is None, timeout)
        if not idle:
            raise RuntimeError(f"The running behavior did not stop within {timeout:g}s")
        self._leave_privacy(restart_senses=True)
        self._raise_head("pause")

    def resume(self) -> None:
        with self._cond:
            if self._state != "paused":
                raise RuntimeError("The pet engine is not paused")
            previous, self._paused_from = self._paused_from or "idle", None
            self._set_state_locked(previous, "resume")
            self._last_resume = self._state_since

    def perform(
        self,
        name: str,
        steps: Sequence[Step],
        priority: int,
        *,
        kind: str = "ambient",
        after_step: Optional[Callable[[int], bool]] = None,
    ) -> Any:
        """Run steps chosen by another controller (the inner mind) as one low-priority behavior.

        Returns a handle whose wait() gives the outcome and each step's result, or a string
        with the reason it was refused: the pet is busy, asleep, paused or closing. The
        engine's own limits still apply (motion budget, quiet hours, a sleeping head), and
        any rule with a higher priority preempts it between steps. kind "ambient" moves
        within the idle share of the motion budget, "responsive" (for someone around) within
        all of it, and "survey" (mapping the house in one go) outside it: its looks are not
        moves of the pet's life and neither use nor need the budget. ``after_step`` runs on the worker thread after each step (it gets the
        step's index); returning False ends the behavior with outcome "aborted"."""
        if kind not in PERFORM_KINDS:
            raise ValueError(f"perform kind must be one of {', '.join(PERFORM_KINDS)}; got {kind!r}")
        rule = Rule(name=name, on=("mind",), actions=tuple(steps), kind=kind, priority=priority)
        with self._cond:
            if self._steered:
                return "busy"
            if self._closing:
                return "closing"
            if self._state not in ("idle", "attentive"):
                return self._state
            if any(b is not None and not b.cancel.is_set() for b in (self._current, self._next)):
                return "busy"
            behavior = _Behavior(rule, "mind", after_step=after_step)
            self._log("rule", rule=name, trigger="mind", priority=priority, cooldown_s=0)
            self._start_locked(behavior)
        return behavior

    @contextmanager
    def steered(self):
        """A person's turn takes precedence over a behavior, between motor steps."""
        with self._cond:
            self._steered = True
            self._cancel_locked()
        try:
            if not self.wait_until_idle(WORKER_JOIN_SECONDS):
                raise RuntimeError("The head did not finish its movement")
            yield
        finally:
            with self._cond:
                self._steered = False
                self._cond.notify_all()

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        """True once no behavior is running or pending (for tests and controllers)."""
        with self._cond:
            return self._cond.wait_for(lambda: self._current is None and self._next is None, timeout)

    def start(self) -> None:
        if self._started:
            raise RuntimeError("The pet engine was already started")
        self._started = True
        if self._wake_request_file is not None:
            self._wake_request_file.unlink(missing_ok=True)
        self._log(
            "start",
            persona=self.rules.persona,
            style="lively" if self.rules.lively else "calm",
            rules=len(self.rules.rules),
            senses=[sense.name for sense in self._senses],
            seed=self.seed,
            privacy_sleep=self._privacy_sleep,
            quiet_hours=self._quiet_hours_text(),
            max_moves_per_hour=self._budget.limit,
        )
        if not self._stop_requested.is_set():
            self._start_senses()

    def run(self, duration: Optional[float] = None) -> Dict[str, Any]:
        """Start, loop until stop(), the duration, the end of every file source or a failure, then close."""
        if duration is not None and duration <= 0:
            raise ConfigError(f"--duration must be > 0 seconds; got {duration}")
        self.start()
        try:
            reason = self._loop(duration)
        finally:
            self.close()
        summary = {
            "reason": reason,
            "seconds": round(self._clock() - self._started_at, 3),
            "events": dict(self._event_counts),
            "behaviors": dict(self._behavior_counts),
            "state": self._state,
            "mood": self._mood.snapshot(),
        }
        self._log("summary", **summary)
        return summary

    def close(self) -> None:
        """Stop senses and the worker, then restore the head posture and turn privacy mode off if we set it.

        The worker first finishes its current step (a gesture always ends with Stop). Ctrl-C is
        ignored until all of this is done, so a second press cannot leave the head moving, down
        or blind. Each restore runs even when an earlier one failed; the first error is raised."""
        if self._closed:
            return
        self._closed = True
        run_ignoring_ctrl_c(self._shut_down, "tapo-pet-shutdown")
        self._raise_fatal()

    def _shut_down(self) -> None:
        """close() in its own thread, so a Ctrl-C cannot cut it short."""
        # Before anything that can fail: the worker exits after its current step, and process
        # exit waits for it (it is not a daemon thread), so its move always gets its Stop.
        with self._cond:
            self._closing = True
            self._cancel_locked()
            busy = self._current
        try:
            if busy is not None:
                self._log("stopping", rule=busy.rule.name, note="finishing the current step first; Ctrl-C is ignored")
            with self._privacy_lock:
                self._stop_senses(release=True)
        finally:
            worker = self._worker
            if worker is not None:
                worker.join(WORKER_JOIN_SECONDS)
                if worker.is_alive():
                    raise RuntimeError(
                        f"The behavior worker did not stop within {WORKER_JOIN_SECONDS:g}s; "
                        "the head posture and privacy mode were not restored"
                    )
            try:
                if self._privacy_on:
                    self._leave_privacy(restart_senses=False)
            finally:
                self._raise_head("shutdown")

    # ------------------------------------------------------------------ loop thread

    def _loop(self, duration: Optional[float]) -> str:
        deadline = None if duration is None else self._clock() + duration
        next_tick = self._clock()
        try:
            while True:
                self._raise_fatal()
                now = self._clock()
                if self._stop_signal is not None:
                    self._log("signal", signal=self._stop_signal)
                    return "stopped"
                if self._stop_requested.is_set():
                    return "stopped"
                if deadline is not None and now >= deadline:
                    return "duration"
                if self._senses and self._all_senses_ended() and self.wait_until_idle(0):
                    return "inputs_ended"
                wake_at = next_tick if deadline is None else min(next_tick, deadline)
                try:
                    event = self._events.get(timeout=max(0.0, min(wake_at - now, self._tick_seconds)))
                except queue.Empty:
                    event = None
                if event is not None:
                    self.handle(event)
                if self._clock() >= next_tick:
                    self.tick()
                    next_tick = self._clock() + self._tick_seconds
        except KeyboardInterrupt:
            return "interrupted"

    def handle(self, event: Event) -> None:
        now = self._clock()
        self._event_counts[event.kind] += 1
        self._log("event", **event.as_dict())
        if self._on_event is not None:
            self._on_event(event)
        with self._cond:
            self._advance_mood_locked(now)
            change = CONDITION_EVENTS.get(event.kind)
            if change is not None:
                name, value = change
                if self._conditions[name] != value:
                    self._conditions[name] = value
                    self._condition_since[name] = now
            self._mood.apply(event.kind)
            if event.kind in SOCIAL_EVENTS:
                self._last_social = now
            self._cond.notify_all()
            if self._state == "paused":
                return
            if event.kind == "wake_request" and self._state != "sleeping":
                self._log("suppressed", trigger=event.kind, reason=f"not sleeping ({self._state})")
                return
        started = self._evaluate(event.kind, now, event)
        if event.kind == "wake_request" and not started:
            with self._cond:
                self._start_locked(_Behavior(INTERNAL_WAKE, event.kind))

    def tick(self) -> None:
        now = self._clock()
        with self._cond:
            self._advance_mood_locked(now)
            if self._state == "attentive" and now - self._last_social >= ATTENTIVE_SECONDS:
                self._set_state_locked("idle", "nobody around")
        if self._wake_request_file is not None and self._take_wake_request():
            self.handle(Event("wake_request", now, {"source": "pet-wake"}))
        self._privacy_schedule()
        if now - self._last_mood_log >= MOOD_LOG_SECONDS:
            self._last_mood_log = now
            with self._cond:
                self._log(
                    "mood",
                    state=self._state,
                    mood=self._mood.snapshot(),
                    conditions=dict(self._conditions),
                    moves_last_hour=self._budget.used(now),
                )
        with self._cond:
            if self._state == "paused":
                return
        self._evaluate(TICK, now, None)

    def _evaluate(self, trigger: str, now: float, event: Optional[Event]) -> bool:
        with self._cond:
            if self._closing or self._steered:
                return False
            busy = [b for b in (self._current, self._next) if b is not None and not b.cancel.is_set()]
            above = max((b.priority for b in busy), default=None)
            arbiter = self._watch_arbiter if self._mode and self._mode() == "guardian" else self._arbiter
            rule = arbiter.choose(trigger, self._situation_locked(now, event), above)
            if rule is None:
                return False
            cooldown = arbiter.arm(rule, now)
            self._log("rule", rule=rule.name, trigger=trigger, priority=rule.priority, cooldown_s=round(cooldown, 1))
            self._start_locked(_Behavior(rule, trigger))
            return True

    def _situation_locked(self, now: float, event: Optional[Event]) -> Situation:
        return Situation(
            now=now,
            state=self._state,
            state_since=self._state_since,
            conditions=dict(self._conditions),
            condition_since=dict(self._condition_since),
            mood=self._mood.state,
            minute_of_day=self._minute_of_day(),
            quiet=self._quiet_now(),
            event=event,
        )

    def _start_locked(self, behavior: _Behavior) -> None:
        if self._current is not None and not self._current.cancel.is_set():
            self._current.cancel.set()
            self._log("preempt", rule=self._current.rule.name, by=behavior.rule.name)
        if self._next is not None:
            self._log("preempt", rule=self._next.rule.name, by=behavior.rule.name, pending=True)
            self._next.finish({"outcome": "preempted", "at_step": 0})
        self._next = behavior
        if self._worker is None:
            # Not a daemon: the interpreter must not kill it mid-move, before the move's Stop. close() ends it.
            self._worker = threading.Thread(target=self._work, name="tapo-pet-worker", daemon=False)
            self._worker.start()
        self._cond.notify_all()

    def _cancel_locked(self) -> None:
        if self._current is not None:
            self._current.cancel.set()
        if self._next is not None:
            self._next.finish({"outcome": "stopped", "at_step": 0})
        self._next = None
        self._cond.notify_all()

    def _advance_mood_locked(self, now: float) -> None:
        night = self._quiet_now() or self._conditions["dark"]
        self._mood.advance(now, sleeping=self._state == "sleeping", night=night)

    def _set_state_locked(self, state: str, reason: str) -> None:
        if state == self._state:
            return
        self._log("state", previous=self._state, state=state, reason=reason)
        self._state = state
        self._state_since = self._clock()
        self._cond.notify_all()

    def _take_wake_request(self) -> bool:
        """Consume a pet-wake request file; deleting it tells pet-wake that a running engine got it."""
        try:
            self._wake_request_file.unlink()
        except FileNotFoundError:
            return False
        return True

    def _privacy_schedule(self) -> None:
        if not self._privacy_sleep:
            return
        quiet = self._quiet_now()
        if self._privacy_on and not quiet:
            self._log("privacy_schedule", reason="quiet hours are over")
            self._leave_privacy(restart_senses=True)
        elif not self._privacy_on and quiet and self.state == "sleeping":
            self._enter_privacy()

    # ------------------------------------------------------------------ worker thread

    def _work(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._next is not None or self._closing)
                if self._closing:
                    if self._next is not None:
                        self._next.finish({"outcome": "stopped", "at_step": 0})
                    self._next = None
                    self._cond.notify_all()
                    return
                behavior, self._next = self._next, None
                self._current = behavior
            try:
                self._run_behavior(behavior)
            except BaseException as exc:
                behavior.finish({"outcome": "failed", "error": f"{type(exc).__name__}: {exc}"})
                self._fail(exc)
            finally:
                behavior.finish({"outcome": "unknown"})
                with self._cond:
                    self._current = None
                    self._cond.notify_all()

    def _run_behavior(self, behavior: _Behavior) -> None:
        rule = behavior.rule
        self._behavior_counts[rule.name] += 1
        self._log("behavior", rule=rule.name, trigger=behavior.trigger, steps=len(rule.actions))
        outcome = self._run_steps(behavior)
        self._log("behavior_end", rule=rule.name, **outcome)
        # A behavior cut short between fall-asleep and sleep (or between wake and wake-up)
        # must not leave an awake pet looking at the floor.
        if self.state != "sleeping":
            self._raise_head(rule.name)
        behavior.finish(outcome)

    def _run_steps(self, behavior: _Behavior) -> Dict[str, Any]:
        for index, step in enumerate(behavior.rule.actions):
            if behavior.cancel.is_set():
                with self._cond:
                    outcome = "stopped" if self._closing or self._state == "paused" else "preempted"
                return {"outcome": outcome, "at_step": index + 1}
            if not self._run_step(behavior, step):
                return {"outcome": "condition_cleared", "at_step": index + 1}
            if behavior.after_step is not None and not behavior.after_step(index):
                return {"outcome": "aborted", "at_step": index + 1}
        return {"outcome": "done"}

    def _raise_head(self, reason: str) -> None:
        if self._head_down:
            self._log("action", rule=reason, step={"gesture": "wake-up"}, result=self.body.gesture("wake-up"))
            self._head_down = False

    def _run_step(self, behavior: _Behavior, step: Step) -> bool:
        """Run one step; False ends the behavior early (a wait_until_not condition cleared)."""
        action, value = step.action, step.value
        quiet = self._quiet_now() or bool(self._mode and self._mode() in ("guardian", "quiet", "privacy"))
        if action in ("sound", "phrase", "say"):
            if quiet:
                return self._skip(behavior, step, "quiet_hours")
            if action == "say":
                text = self._say_text(value)
                if text is None:
                    return self._skip(behavior, step, "owner_name_unknown")
                return self._done(behavior, step, self.body.say(text))
            method = self.body.sound if action == "sound" else self.body.phrase
            return self._done(behavior, step, method(value))
        if action == "gesture":
            return self._gesture(behavior, step, value)
        if action == "look":
            if self._head_down:
                return self._skip(behavior, step, "head_down")
            if not self._take_motion(behavior.rule):
                return self._skip(behavior, step, "motion_budget")
            return self._done(behavior, step, self.body.look_at(value["pan"], value["tilt"], value["speed"]))
        if action == "express":
            return self._express(behavior, step, quiet)
        if action == "wait":
            self._wait(behavior, value * self._time_scale, None)
            return True
        if action == "wait_until_not":
            return not self._wait(behavior, step.timeout * self._time_scale, value)
        if action == "sleep":
            if not self._enter_sleep(behavior):
                return self._skip(behavior, step, "stopped")
            return self._done(behavior, step, {"state": "sleeping", "privacy": self._privacy_on})
        if action == "wake":
            self._leave_sleep()
            return self._done(behavior, step, {"state": "idle"})
        if action == "set_state":
            with self._cond:
                self._set_state_locked(value, f"rule {behavior.rule.name}")
            return True
        raise RuntimeError(f"Unsupported step action: {action}")

    def _say_text(self, text: str) -> Optional[str]:
        return fill_say_text(text, self._pet_name)

    def _done(self, behavior: _Behavior, step: Step, result: Any) -> bool:
        self._log("action", rule=behavior.rule.name, step=step.as_dict(), result=result)
        behavior.results.append({"step": step.as_dict(), "result": result})
        return True

    def _skip(self, behavior: _Behavior, step: Step, reason: str) -> bool:
        self._log("skip", rule=behavior.rule.name, step=step.as_dict(), reason=reason)
        behavior.results.append({"step": step.as_dict(), "skipped": reason})
        return True

    def _motion_limit(self, kind: str) -> Optional[int]:
        """The moves of the budget a behavior of ``kind`` may use: idle life ("ambient") a share, the rest all."""
        return math.floor(self._budget.limit * AMBIENT_MOTION_SHARE) if kind == "ambient" else None

    def _take_motion(self, rule: Rule) -> bool:
        if rule.kind == "survey":
            return True
        limit = self._motion_limit(rule.kind)
        with self._cond:
            allowed = self._budget.take(self._clock(), limit)
            if allowed:
                self._mood.spend(MOTION_ENERGY_COST)
            return allowed

    def _gesture(self, behavior: _Behavior, step: Step, name: str) -> bool:
        posture = POSTURE_GESTURES.get(name)
        if posture == "down" and self._head_down:
            return self._skip(behavior, step, "head_already_down")
        if posture == "up" and not self._head_down:
            return self._skip(behavior, step, "head_not_down")
        # Raising the head after fall-asleep is never skipped: the posture must come back home.
        if posture != "up" and not self._take_motion(behavior.rule):
            return self._skip(behavior, step, "motion_budget")
        result = self.body.gesture(name)
        if posture is not None:
            self._head_down = posture == "down"
        return self._done(behavior, step, result)

    def _express(self, behavior: _Behavior, step: Step, quiet: bool) -> bool:
        spec = resolve_emotion(self.config, step.value)
        motion = self._take_motion(behavior.rule)
        if motion and not quiet:
            return self._done(behavior, step, self.body.express(step.value))
        if motion:
            return self._done(behavior, step, {"muted": "quiet_hours", **self.body.gesture(spec.gesture)})
        if not quiet:
            return self._done(behavior, step, {"motion_skipped": "motion_budget", **self.body.sound(spec.sound)})
        return self._skip(behavior, step, "quiet_hours_and_motion_budget")

    def _wait(self, behavior: _Behavior, seconds: float, condition: Optional[str]) -> bool:
        """Wait up to ``seconds`` (real time); True when ``condition`` cleared first, False on timeout or cancel."""
        deadline = time.monotonic() + seconds
        with self._cond:
            while True:
                if behavior.cancel.is_set() or self._closing:
                    return False
                if condition is not None and not self._conditions[condition]:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)

    def _enter_sleep(self, behavior: _Behavior) -> bool:
        """Fall asleep once the good-night line ends, unless the behavior was stopped meanwhile (someone talked
        to the pet: pause() holds the state, or it woke): False then."""
        # Let the good-night line finish before the camera may go dark.
        wait_for_speaker(self.body)
        with self._cond:
            if behavior.cancel.is_set():
                return False
            self._set_state_locked("sleeping", "sleep step")
        if self._privacy_sleep and self._quiet_now():
            self._enter_privacy()
        return True

    def _leave_sleep(self) -> None:
        # Awake first: while privacy mode is being switched off (and the camera resumes),
        # the privacy schedule must not see a sleeping pet without privacy and switch it back on.
        with self._cond:
            self._set_state_locked("idle", "wake step")
        self._leave_privacy(restart_senses=True)

    def _native_privacy(self, enabled: bool) -> Any:
        from ..tapo_native import native_set_privacy

        return native_set_privacy(self.config, enabled, self.config.native_auth)

    def _enter_privacy(self) -> None:
        with self._privacy_lock:
            # Checked again under the lock: a wake step (or pause or close) may have run since the caller looked.
            with self._cond:
                still_asleep = self._state == "sleeping" and not self._closing
            if self._privacy_on or not still_asleep or not self._quiet_now():
                return
            self._stop_senses(release=True)
            result = self._set_privacy(True)
            self._privacy_on = True
            self._log(
                "privacy",
                enabled=True,
                result=result,
                note="the camera stops video and audio; only the end of quiet hours or pet-wake wakes the pet now",
            )

    def _leave_privacy(self, restart_senses: bool) -> None:
        with self._privacy_lock:
            if not self._privacy_on:
                return
            result = self._set_privacy(False)
            self._privacy_on = False
            self._log("privacy", enabled=False, result=result)
            if restart_senses:
                # The camera needs a moment before it streams again.
                time.sleep(PRIVACY_RESUME_SECONDS * self._time_scale)
                self._start_senses()

    # ------------------------------------------------------------------ senses

    def _start_senses(self) -> None:
        if self._closed:
            return
        with self._cond:
            self._ended_senses = set()
        self._sense_threads = []
        for sense in self._senses:
            thread = SenseThread(sense.name, lambda stop, s=sense: s.run(stop, self.inject), self._on_sense_exit)
            self._sense_threads.append(thread)
            thread.start()

    def _stop_senses(self, release: bool) -> None:
        threads, self._sense_threads = self._sense_threads, []
        for thread in threads:
            thread.stop()
        if release:
            for sense in self._senses:
                sense.release()

    def _on_sense_exit(self, name: str, outcome: str, error: Optional[BaseException]) -> None:
        if error is not None:
            self._fail(error)
            return
        if outcome == "ended":
            with self._cond:
                self._ended_senses.add(name)
            self._log("sense_ended", sense=name)
            self._events.put(None)

    def _all_senses_ended(self) -> bool:
        with self._cond:
            return bool(self._senses) and len(self._ended_senses) == len(self._senses)

    # ------------------------------------------------------------------ helpers

    def _fail(self, error: BaseException) -> None:
        with self._cond:
            if self._fatal is None:
                self._fatal = error
            self._cond.notify_all()
        self._events.put(None)

    def _raise_fatal(self) -> None:
        with self._cond:
            error = None if self._fatal_raised else self._fatal
            self._fatal_raised = self._fatal_raised or error is not None
        if error is not None:
            raise error

    def _quiet_now(self) -> bool:
        return self.config.quiet_hours is not None and time_in_window(self._minute_of_day(), self.config.quiet_hours)

    def _minute_of_day(self) -> int:
        now = self._wall_clock()
        return now.hour * 60 + now.minute

    def _quiet_hours_text(self) -> Optional[str]:
        if self.config.quiet_hours is None:
            return None
        start, end = self.config.quiet_hours
        return f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"

    def _log(self, record_type: str, /, **fields: Any) -> None:
        if not self._verbose and record_type in VERBOSE_ONLY_RECORDS:
            return
        record = {
            "type": record_type,
            "t": round(self._clock() - self._started_at, 3),
            "at": computer_time(),
            **fields,
        }
        self._log_fn(sanitize(record))


# ---------------------------------------------------------------------------
# One-shot sequences (hatch) and the persistent pet state


def run_sequence(config: Config, body: Any, steps: Sequence[Step], *, time_scale: float = 1.0) -> List[Dict[str, Any]]:
    """Run a fixed sequence of body steps (no rules, budget or quiet hours), then let the speaker finish.

    A sequence cut short (Ctrl-C, an error) between fall-asleep and wake-up still raises the head."""
    results: List[Dict[str, Any]] = []
    head_down = False
    try:
        for step in steps:
            if step.action == "wait":
                time.sleep(step.value * time_scale)
                result: Any = {"waited": step.value}
            elif step.action == "express":
                result = body.express(step.value)
            elif step.action == "gesture":
                posture = POSTURE_GESTURES.get(step.value)
                if posture == "up":
                    # Attempted once: replaying it after a half-done raise would overshoot.
                    head_down = False
                result = body.gesture(step.value)
                if posture == "down":
                    head_down = True
            elif step.action == "say":
                text = fill_say_text(step.value, pet_name(config, active_persona(config)))
                result = {"skipped": "owner_name_unknown"} if text is None else body.say(text)
            elif step.action in ("sound", "phrase"):
                result = body.sound(step.value) if step.action == "sound" else body.phrase(step.value)
            else:
                raise ConfigError(f"Sequences cannot use '{step.action}' steps")
            results.append({"step": step.as_dict(), "result": sanitize(result)})
    finally:
        if head_down:
            results.append({"step": {"gesture": "wake-up"}, "result": sanitize(body.gesture("wake-up")), "restore": True})
    wait_for_speaker(body)
    return results


def state_file() -> Path:
    return paths.home() / STATE_FILE


def load_state() -> Dict[str, Any]:
    path = state_file()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Pet state file must be a JSON object: {path}")
    return raw


def write_json_atomic(path: Path, data: Dict[str, Any]) -> Path:
    """Readers (and other processes) see either no file, the old one or the complete new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return path


def save_state(state: Dict[str, Any]) -> Path:
    return write_json_atomic(state_file(), state)


def hatch(
    config: Config,
    body: Any,
    rules: RuleSet,
    *,
    again: bool = False,
    record: bool = True,
    wall_clock: Optional[WallClock] = None,
    time_scale: float = 1.0,
) -> Dict[str, Any]:
    """The first-boot show: rise from looking down, look around, chirp, say hello, be happy.

    Records hatched_at in <home>/state.json and refuses to repeat unless ``again``;
    with ``record=False`` (dry run) nothing is written and nothing is refused."""
    state = load_state()
    previous = state.get("hatched_at")
    if previous and record and not again:
        raise ConfigError(f"Already hatched at {previous}. Use --again to play the hatching again.")
    steps = run_sequence(config, body, rules.sequence("hatch"), time_scale=time_scale)
    result: Dict[str, Any] = {"hatched": True, "persona": rules.persona, "steps": steps}
    if previous:
        result["previously_hatched_at"] = previous
    if record:
        state["hatched_at"] = (wall_clock or config.now)().isoformat(timespec="seconds")
        result["hatched_at"] = state["hatched_at"]
        result["state_file"] = str(save_state(state))
    else:
        result["dry_run"] = True
    return result


def wake_request_file(camera_profile: str) -> Path:
    """One request file per camera profile, so pets of several cameras can share a bridge home."""
    if not camera_profile:
        return paths.runtime_dir() / WAKE_REQUEST_FILE
    stem, suffix = WAKE_REQUEST_FILE.rsplit(".", 1)
    return paths.runtime_dir() / f"{stem}-{quote(camera_profile, safe='')}.{suffix}"


def request_wake(camera_profile: str, timeout: float = WAKE_PICKUP_SECONDS) -> Dict[str, Any]:
    """Ask the pet engine running for this camera profile (another process, same bridge home) to wake up.

    The engine checks for the request file about once per second, also during privacy
    sleep, and deletes it when it takes it. If nobody took it within ``timeout`` the
    request is withdrawn and this fails: no pet engine is running for this camera."""
    if timeout <= 0:
        raise ConfigError(f"--timeout must be > 0 seconds; got {timeout}")
    path = wake_request_file(camera_profile)
    requested_at = computer_time()
    write_json_atomic(path, {"requested_at": requested_at})
    started = time.monotonic()
    deadline = started + timeout
    while path.exists():
        if time.monotonic() >= deadline:
            path.unlink(missing_ok=True)
            camera = f"--camera {camera_profile}" if camera_profile else "no --camera profile"
            raise RuntimeError(
                f"No running pet engine took the wake request within {timeout:g}s. "
                f"Is '{cli_name()} pet' running with this bridge home ({paths.home()}) and {camera}?"
            )
        time.sleep(0.1)
    return {
        "wake_requested": True,
        "camera_profile": camera_profile or None,
        "requested_at": requested_at,
        "picked_up_after_seconds": round(time.monotonic() - started, 2),
        "note": "The engine wakes the pet only if it is asleep; its JSON log shows what happened.",
    }
