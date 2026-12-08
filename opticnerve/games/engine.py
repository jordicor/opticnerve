"""Deterministic engine shared by the party games.

A GameController runs setup -> intro -> calibrate -> rounds -> finish against a body
(Body when live, RecordingBody for --dry-run) and a PlayerDetector:

  - timers and random choices come from an injected clock/sleep and a seeded
    random.Random, so the same seed replays the same game plan;
  - judging runs on frame timestamps (video time), anchored to the moment the image
    settled or the freeze started, never on wall-clock guesses;
  - every step is one JSON object per line on stdout (EventLog);
  - a short replay (reference frame + caught frame with the boxes drawn) stays in
    memory and is written to <runtime>/games/<timestamp>/ only with save_replay.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .. import paths
from ..errors import ConfigError
from ..launcher import cli_name
from ..security import mask_secret
from ..vision import require_cv2, write_image
from .vision import (
    DEFAULT_THRESHOLD,
    MIN_STILL_SECONDS,
    Box,
    IouTracker,
    JudgeSettings,
    LensCoverDetector,
    MotionJudge,
    MotionMeter,
    NoiseCalibration,
    NoiseCalibrator,
    PlayerDetector,
    SettleDetector,
    edge_density,
    median,
    position_label,
    select_players,
)

GRACE_SECONDS = 0.5
KIDS_GRACE_SECONDS = 1.0
FRAME_TIMEOUT_SECONDS = 5.0
MIN_DETECTION_FRAMES = 2
MIN_CALIBRATION_SAMPLES = 3
QUIET_POLL_SECONDS = 0.05
QUIET_TIMEOUT_SECONDS = 90.0
MAX_REPLAY_ENTRIES = 12
MAX_ROUNDS = 50
MAX_PLAYERS = 12
POSITION_PHRASES = {"left": "game-left", "center": "game-center", "right": "game-right"}
# A small head movement toward the caught player's side of the image.
NOD_GESTURES = {"left": "peek-left", "center": "yes", "right": "peek-right"}
CAUGHT_COLOR = (0, 0, 255)
PLAYER_COLOR = (0, 200, 0)
TURN_THREAD_NAME = "tapo-game-turn"

Clock = Callable[[], float]
Sleep = Callable[[float], Any]


def _print_line(line: str) -> None:
    print(line, flush=True)


class EventLog:
    """One JSON object per line for every game step; ``t`` is seconds since the log started."""

    def __init__(self, game: str, *, clock: Clock = time.monotonic, write: Optional[Callable[[str], None]] = None):
        self.game = game
        self.clock = clock
        self.started = clock()
        self.events: List[Dict[str, Any]] = []
        self._write = write or _print_line
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> Dict[str, Any]:
        record = {"game": self.game, "event": event, "t": round(self.clock() - self.started, 3), **fields}
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.events.append(record)
            self._write(line)
        return record


@dataclass(frozen=True)
class GameOptions:
    rounds: int = 5
    min_wait: float = 2.0
    max_wait: float = 5.0
    min_observe: float = 2.0
    max_observe: float = 4.0
    kids: bool = False
    seed: Optional[int] = None
    max_players: int = 6
    setup_seconds: float = 2.0
    calibrate_seconds: float = 2.0
    grace_seconds: Optional[float] = None
    threshold: float = DEFAULT_THRESHOLD
    between_seconds: float = 1.0
    settle_timeout: float = 8.0
    min_still_seconds: float = MIN_STILL_SECONDS
    tick_seconds: float = 0.6
    save_replay: bool = False

    def validate(self) -> None:
        if not 1 <= self.rounds <= MAX_ROUNDS:
            raise ConfigError(f"--rounds must be within 1..{MAX_ROUNDS}; got {self.rounds}")
        if not 0.0 < self.min_wait <= self.max_wait <= 60.0:
            raise ConfigError(f"Need 0 < --min-wait <= --max-wait <= 60 seconds; got {self.min_wait}, {self.max_wait}")
        if not 0.0 < self.min_observe <= self.max_observe <= 30.0:
            raise ConfigError(
                f"Need 0 < --observe-min <= --observe-max <= 30 seconds; got {self.min_observe}, {self.max_observe}"
            )
        if not 1 <= self.max_players <= MAX_PLAYERS:
            raise ConfigError(f"--max-players must be within 1..{MAX_PLAYERS}; got {self.max_players}")
        if self.setup_seconds <= 0 or self.calibrate_seconds <= 0:
            raise ConfigError(
                f"--setup-seconds and --calibrate-seconds must be > 0; got {self.setup_seconds}, {self.calibrate_seconds}"
            )
        if self.grace_seconds is not None and not 0.0 <= self.grace_seconds <= 10.0:
            raise ConfigError(f"--grace must be within 0..10 seconds; got {self.grace_seconds}")
        if self.seed is not None and self.seed < 0:
            raise ConfigError(f"--seed must be >= 0; got {self.seed}")
        if self.between_seconds < 0 or self.settle_timeout <= 0 or self.min_still_seconds < 0 or self.tick_seconds <= 0:
            raise ConfigError("Game timings must be positive")
        JudgeSettings(threshold=self.threshold, kids=self.kids)

    @property
    def grace(self) -> float:
        if self.grace_seconds is not None:
            return self.grace_seconds
        return KIDS_GRACE_SECONDS if self.kids else GRACE_SECONDS

    def judge_settings(self) -> JudgeSettings:
        return JudgeSettings(threshold=self.threshold, kids=self.kids)

    def public_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["grace_seconds"] = self.grace
        return data


@dataclass(frozen=True)
class RoundTiming:
    wait: float
    observe: float


def draw_round_timing(rng: random.Random, options: GameOptions) -> RoundTiming:
    """The seeded random part of one round: how long players may move, how long the pet watches."""
    wait = rng.uniform(options.min_wait, options.max_wait)
    observe = rng.uniform(options.min_observe, options.max_observe)
    return RoundTiming(wait=wait, observe=observe)


@dataclass(frozen=True)
class Player:
    """An anonymous player of one detection pass, numbered left to right."""

    number: int
    box: Box
    position: str

    def as_dict(self) -> Dict[str, Any]:
        return {"player": self.number, "position": self.position, "box": self.box.as_dict()}


def number_players(boxes: Sequence[Box], shape: Tuple[int, ...]) -> List[Player]:
    height, width = int(shape[0]), int(shape[1])
    ordered = sorted(boxes, key=lambda box: (box.center_x, box.y))
    return [
        Player(number=index, box=box.expanded(width, height), position=position_label(box, width))
        for index, box in enumerate(ordered, start=1)
    ]


class GameStopped(Exception):
    """The panel asked for the body back between game steps."""


class LensCovered(Exception):
    """Raised from the frame loop when a player covered the lens (the pica pared goal)."""

    def __init__(self, timestamp: float):
        super().__init__("lens covered")
        self.timestamp = timestamp


class BackgroundCall:
    """Runs one blocking body call (a head turn) in a thread while the caller watches the video.

    The thread is not a daemon: an interrupted game still lets the move finish and send
    its PTZ Stop before the process exits."""

    def __init__(self, target: Callable[[], Dict[str, Any]], name: str = TURN_THREAD_NAME):
        self._target = target
        self._result: Dict[str, Any] = {}
        self._error: Optional[BaseException] = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._result = self._target()
        except BaseException as exc:
            self._error = exc
        finally:
            self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def failed(self) -> bool:
        return self._done.is_set() and self._error is not None

    def finish(self) -> None:
        """Wait for the call to end, also when the wait is interrupted (Ctrl-C): the
        interrupt is raised again only once the move ended, never with the head halfway.

        It waits on an Event, never on Thread.join(): before Python 3.13, a Ctrl-C inside
        join() releases the running thread's internal lock and marks it stopped, so the
        next join() returns at once and the interpreter can crash when the thread ends."""
        try:
            self._done.wait()
        except BaseException:
            self._done.wait()
            raise

    def join(self) -> Dict[str, Any]:
        self._done.wait()
        if self._error is not None:
            raise self._error
        return self._result


def annotate(frame: Any, players: Sequence[Player], caught: Optional[int]) -> Any:
    """A BGR copy of ``frame`` with every player's box (the caught one in red)."""
    cv2 = require_cv2()
    image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    for player in players:
        color = CAUGHT_COLOR if player.number == caught else PLAYER_COLOR
        box = player.box
        cv2.rectangle(image, (box.x, box.y), (box.x + box.width - 1, box.y + box.height - 1), color, 2)
        cv2.putText(image, f"P{player.number}", (box.x + 2, max(12, box.y + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return image


@dataclass
class ReplayEntry:
    info: Dict[str, Any]
    reference: Any
    caught: Any


class Replay:
    """Proof for the eliminations of one game, kept in memory only (at most ``limit`` entries)."""

    def __init__(self, limit: int = MAX_REPLAY_ENTRIES):
        self.limit = limit
        self.entries: List[ReplayEntry] = []

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, info: Dict[str, Any], reference: Any, caught_frame: Any, players: Sequence[Player]) -> bool:
        if len(self.entries) >= self.limit:
            return False
        number = int(info["player"])
        self.entries.append(
            ReplayEntry(
                info=dict(info), reference=annotate(reference, players, number), caught=annotate(caught_frame, players, number)
            )
        )
        return True

    def clear(self) -> None:
        self.entries.clear()

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=False)
        manifest: List[Dict[str, Any]] = []
        for index, entry in enumerate(self.entries, start=1):
            stem = f"{index:02d}-round{entry.info['round']}-player{entry.info['player']}"
            files = {"reference": f"{stem}-reference.jpg", "caught": f"{stem}-caught.jpg"}
            for kind, name in files.items():
                write_image(folder / name, getattr(entry, kind))
            manifest.append({**entry.info, **files})
        (folder / "replay.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return folder


def games_dir() -> Path:
    path = paths.runtime_dir() / "games"
    path.mkdir(parents=True, exist_ok=True)
    return path


def replay_folder() -> Path:
    return games_dir() / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


@dataclass
class GameResult:
    game: str
    seed: int
    rounds_played: int
    players: int
    remaining: int
    eliminations: List[Dict[str, Any]] = field(default_factory=list)
    winner: Optional[Dict[str, Any]] = None
    interrupted: bool = False
    replay: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GameController:
    """State machine shared by the games: setup -> intro -> calibrate -> rounds -> finish.

    Subclasses implement play_round(number) and return False once the game is decided.
    Ctrl-C ends the game cleanly: the game-over line is skipped, cleanup() still runs (the
    head turns back to the players) and the result reports ``interrupted``; the caller
    closes the body (and with it the streams)."""

    game = "game"
    intro_phrase = "game-intro"
    uses_lens_cover = False

    def __init__(
        self,
        body: Any,
        detector: PlayerDetector,
        options: GameOptions,
        *,
        events: Optional[EventLog] = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
    ):
        options.validate()
        self.body = body
        self.detector = detector
        self.options = options
        self.clock = clock
        self.sleep = sleep
        self.events = events or EventLog(self.game, clock=clock)
        self.seed = options.seed if options.seed is not None else random.SystemRandom().randrange(2**32)
        self.rng = random.Random(self.seed)
        self.judge_settings = options.judge_settings()
        self.state = "idle"
        self.phase = ""
        self.round = 0
        self.setup_players: List[Player] = []
        self.remaining = 0
        self.eliminations: List[Dict[str, Any]] = []
        self.winner: Optional[Dict[str, Any]] = None
        self.calibration: Optional[NoiseCalibration] = None
        self.lens: Optional[LensCoverDetector] = None
        self.replay = Replay()
        self.frame_shape: Tuple[int, ...] = ()
        self._frames: Any = None
        self._counter = 0
        self.cancel: Optional[threading.Event] = None

    # -- driver ---------------------------------------------------------------

    def run(self) -> GameResult:
        self.emit("start", seed=self.seed, options=self.options.public_dict())
        interrupted = False
        failure: Optional[Exception] = None
        replay: Optional[str] = None
        try:
            self.check_stop()
            self.set_state("setup")
            self.setup()
            self.set_state("intro")
            self.intro()
            self.set_state("calibrate")
            self.calibrate()
            try:
                for number in range(1, self.options.rounds + 1):
                    self.round = number
                    self.set_state("round", round=number)
                    if not self.play_round(number):
                        break
            except LensCovered as covered:
                self.emit("lens_covered", round=self.round, phase=self.phase, video_time=round(covered.timestamp, 3))
                self.announce_winner("lens-covered")
            self.set_state("finish")
            self.finish()
        except (KeyboardInterrupt, GameStopped):
            interrupted = True
            self.emit("interrupted", state=self.state, phase=self.phase, round=self.round)
        except Exception as exc:
            failure = exc
            self.emit("error", state=self.state, phase=self.phase, round=self.round, message=mask_secret(str(exc)))
            raise
        finally:
            replay = self.wind_down(failure)
        result = GameResult(
            game=self.game,
            seed=self.seed,
            rounds_played=self.round,
            players=len(self.setup_players),
            remaining=self.remaining,
            eliminations=list(self.eliminations),
            winner=self.winner,
            interrupted=interrupted,
            replay=replay,
        )
        self.emit("result", **result.as_dict())
        return result

    def play_round(self, number: int) -> bool:
        raise NotImplementedError

    def prepare_view(self) -> None:
        """Hook run before setup: point the head at the players."""

    def cleanup(self) -> None:
        """Hook run when the game ends for any reason (stop music, turn back, ...)."""

    def decided(self) -> bool:
        """True once the players still in end the game."""
        return self.remaining == 0

    def wind_down(self, failure: Optional[Exception]) -> Optional[str]:
        """Run cleanup() and close_replay() however the game ended; returns the replay folder.

        Their errors are reported as ``cleanup_error`` events. After a game error they become
        notes on it and that error stays the one raised; otherwise the first one is raised."""
        errors: List[Tuple[str, Exception]] = []
        replay: Optional[str] = None
        try:
            try:
                self.cleanup()
            except Exception as exc:
                errors.append(("cleanup", exc))
        finally:
            # A second Ctrl-C during cleanup() still closes the replay before it ends the run.
            try:
                replay = self.close_replay()
            except Exception as exc:
                errors.append(("close_replay", exc))
        for step, exc in errors:
            message = mask_secret(str(exc))
            self.emit("cleanup_error", step=step, message=message)
            if failure is not None:
                failure.add_note(f"Ending the game failed too ({step}): {message}")
        if failure is None and errors:
            raise errors[0][1]
        return replay

    # -- phases -----------------------------------------------------------------

    def setup(self) -> None:
        self.prepare_view()
        tracker = IouTracker()
        frames = 0
        start: Optional[float] = None
        while True:
            timestamp, frame = self.next_frame()
            start = timestamp if start is None else start
            tracker.update(self.detector.detect(frame))
            frames += 1
            if timestamp - start >= self.options.setup_seconds and frames >= MIN_DETECTION_FRAMES:
                break
        self.frame_shape = tuple(frame.shape)
        boxes = select_players(tracker.tracks, frames, self.options.max_players)
        if not boxes:
            self.emit("no_players", frames=frames)
            self.body.phrase("game-no-players", wait=True)
            self.wait_quiet()
            raise RuntimeError(
                "No players detected: stand 2-6 m in front of the camera with your whole body in view and good light, "
                "then start the game again"
            )
        self.setup_players = number_players(boxes, self.frame_shape)
        self.remaining = len(self.setup_players)
        self.emit("players", count=self.remaining, players=[player.as_dict() for player in self.setup_players])
        self.body.phrase("game-count")

    def intro(self) -> None:
        self.body.phrase(self.intro_phrase, wait=True)
        self.wait_quiet()

    def calibrate(self) -> None:
        self.body.phrase("game-calibrate", wait=True)
        self.wait_quiet()
        calibrator = NoiseCalibrator({player.number: player.box for player in self.setup_players}, self.frame_shape)
        meter = MotionMeter()
        densities: List[float] = []
        start: Optional[float] = None
        while True:
            timestamp, frame = self.next_frame()
            start = timestamp if start is None else start
            mask = meter.update(frame)
            if mask is not None:
                calibrator.add(mask)
            if self.uses_lens_cover:
                densities.append(edge_density(frame))
            if timestamp - start >= self.options.calibrate_seconds and calibrator.samples >= MIN_CALIBRATION_SAMPLES:
                break
        self.calibration = calibrator.result(cap=self.options.threshold)
        lens: Dict[str, Any] = {}
        if self.uses_lens_cover:
            self.lens = LensCoverDetector(median(densities))
            lens = {"edge_baseline": round(self.lens.baseline, 5)}
        self.emit("calibration", **self.calibration.as_dict(), **lens)
        self.body.phrase("game-ready", wait=True)
        self.wait_quiet()

    def finish(self) -> None:
        self.body.phrase("game-over", wait=True)
        self.wait_quiet()
        self.emit("game_over", rounds=self.round, players=len(self.setup_players), remaining=self.remaining, winner=self.winner)

    # -- judging ----------------------------------------------------------------

    def judge_freeze(self, anchor: float, observe_seconds: float) -> Tuple[List[Player], Optional[List[Dict[str, Any]]]]:
        """Judge one freeze that started at video time ``anchor``.

        Frames before the anchor are skipped; players are detected during the grace
        period (at least MIN_DETECTION_FRAMES frames), then watched with fixed boxes for
        ``observe_seconds`` of video. Returns (players seen, eliminations).

        Players are anonymous across rounds, so with more people in view than players still
        in (a caught player who stayed) nobody can be judged fairly: the eliminations are
        then None and the round is not judged."""
        check_lens = self.uses_lens_cover
        self.phase = "grace"
        grace_end = anchor + self.options.grace
        tracker = IouTracker()
        frames = 0
        while True:
            timestamp, frame = self.next_frame(check_lens=check_lens)
            if timestamp < anchor:
                continue
            tracker.update(self.detector.detect(frame))
            frames += 1
            if timestamp >= grace_end and frames >= MIN_DETECTION_FRAMES:
                break
        boxes = select_players(tracker.tracks, frames, self.options.max_players)
        players = number_players(boxes, self.frame_shape)
        self.emit("detections", round=self.round, count=len(players), players=[player.as_dict() for player in players])
        if not players:
            return [], []
        if len(players) > self.remaining:
            self.emit("extra_players", round=self.round, visible=len(players), remaining=self.remaining)
            return players, None
        if self.calibration is None:
            raise RuntimeError("judge_freeze() needs a calibration first")
        judge = MotionJudge(
            {player.number: player.box for player in players}, self.calibration, self.judge_settings, self.frame_shape
        )
        by_number = {player.number: player for player in players}
        meter = MotionMeter()
        self.phase = "observe"
        self.emit("observe", round=self.round, seconds=round(observe_seconds, 3))
        timestamp, reference = self.next_frame(check_lens=check_lens)
        meter.update(reference)
        end = timestamp + observe_seconds
        caught: List[Dict[str, Any]] = []
        while timestamp < end:
            timestamp, frame = self.next_frame(check_lens=check_lens)
            mask = meter.update(frame)
            for number in judge.update(mask):
                player = by_number[number]
                entry = {
                    "round": self.round,
                    "player": number,
                    "position": player.position,
                    "metric": round(judge.out[number], 4),
                    "limit": round(judge.limits[number], 4),
                    "video_time": round(timestamp - anchor, 3),
                }
                caught.append(entry)
                self.emit("eliminated", **entry)
                self.replay.add(entry, reference, frame, players)
        self.emit(
            "judged",
            round=self.round,
            players=[
                {"player": key, "peak": round(judge.peaks[key], 4), "limit": round(judge.limits[key], 4), "out": key in judge.out}
                for key in sorted(judge.limits)
            ],
        )
        return players, caught

    def apply_round(self, players: List[Player], caught: Optional[List[Dict[str, Any]]]) -> None:
        """Count the eliminations and announce them: caught sound + phrase, a nod toward the
        player's side and their position, then (while the game goes on) ask whoever is out to
        step out of view; "nobody-moved" when nobody was caught. ``caught`` None (round not
        judged, see judge_freeze) asks the same and counts nothing."""
        self.phase = "announce"
        if not players:
            self.emit("no_players_visible", round=self.round)
            self.body.phrase("cant-see")
            self.wait_quiet()
            return
        if caught is None:
            self.body.phrase("game-too-many")
            self.body.phrase("game-step-out")
            self.wait_quiet()
            return
        self.eliminations.extend(caught)
        self.remaining = max(0, self.remaining - len(caught))
        if not caught:
            self.emit("nobody_moved", round=self.round)
            self.body.phrase("nobody-moved")
        for entry in caught:
            self.body.sound("caught")
            self.body.phrase("caught")
            self.head_call(self.body.gesture, NOD_GESTURES[entry["position"]])
            self.body.phrase(POSITION_PHRASES[entry["position"]])
        if caught and not self.decided() and self.round < self.options.rounds:
            self.body.phrase("game-step-out")
        self.wait_quiet()

    def announce_winner(self, reason: str, **details: Any) -> None:
        self.winner = {"round": self.round, "reason": reason, **details}
        self.emit("winner", **self.winner)
        self.body.phrase("winner")
        self.body.sound("win")
        self.head_call(self.body.gesture, "happy-dance")
        self.wait_quiet()

    # -- helpers ----------------------------------------------------------------

    def emit(self, event: str, **fields: Any) -> Dict[str, Any]:
        return self.events.emit(event, **fields)

    def set_state(self, state: str, **fields: Any) -> None:
        self.state = state
        self.phase = ""
        self.emit("state", state=state, **fields)

    def head_call(self, move: Callable[..., Dict[str, Any]], *args: Any) -> Dict[str, Any]:
        """Run one head move (a turn, a gesture) in a worker that is always waited out, so a
        Ctrl-C never stops the head halfway and gestures still end where they started."""
        worker = BackgroundCall(lambda: move(*args))
        worker.finish()
        return worker.join()

    def next_frame(self, check_lens: bool = False) -> Tuple[float, Any]:
        """The next new frame (timestamp, frame); raises LensCovered when checking the lens."""
        self.check_stop()
        if self._frames is None:
            self._frames = self.body.frames()
        try:
            deadline = time.monotonic() + FRAME_TIMEOUT_SECONDS
            while True:
                try:
                    self._counter, timestamp, frame = self._frames.wait_for_new(
                        self._counter, timeout=0.25 if self.cancel is not None else FRAME_TIMEOUT_SECONDS
                    )
                    break
                except TimeoutError:
                    self.check_stop()
                    if self.cancel is None or time.monotonic() >= deadline:
                        raise
        except EOFError as exc:
            raise RuntimeError("The video source ended during the game; replay recorded clips with loop-file:<path>") from exc
        if check_lens and self.lens is not None and self.lens.update(frame):
            raise LensCovered(timestamp)
        return timestamp, frame

    def wait_settled(
        self,
        worker: Optional[BackgroundCall] = None,
        *,
        require_motion: bool,
        min_seconds: float = 0.0,
        check_lens: bool = False,
    ) -> float:
        """Video time of the first frame of a stable image after the head moved.

        With ``worker`` the head is still being moved by that thread: its errors are raised
        right away and the image only counts as settled once it finished. Without required
        motion, an image never seen moving counts only after ``min_seconds`` of video.

        With ``check_lens`` a covered lens wins once the worker finished and, with required
        motion, the image was seen moving: delayed frames of a still plain wall (stream
        latency longer than the turn) never count. A lens covered during the whole turn
        shows no motion: it wins at the settle timeout instead of failing."""
        detector = SettleDetector(min_still_seconds=self.options.min_still_seconds, require_motion=require_motion)
        lens = self.lens if check_lens else None
        if lens is not None:
            lens.reset()
        covered = False
        start: Optional[float] = None
        while True:
            timestamp, frame = self.next_frame()
            if worker is not None and worker.failed:
                worker.join()
            start = timestamp if start is None else start
            settled = detector.update(frame, self.body.seconds_since_motion())
            head_done = worker is None or worker.done
            if lens is not None:
                covered = lens.update(frame)
                if covered and head_done and (detector.saw_motion or not require_motion):
                    raise LensCovered(timestamp)
            if settled and head_done and (detector.saw_motion or timestamp - start >= min_seconds):
                self.emit(
                    "settled",
                    round=self.round,
                    phase=self.phase,
                    waited=round(timestamp - start, 3),
                    motion_seen=detector.saw_motion,
                )
                return timestamp
            if timestamp - start > self.options.settle_timeout:
                if require_motion and not detector.saw_motion:
                    if covered and head_done:
                        raise LensCovered(timestamp)
                    raise RuntimeError(
                        f"The image never moved within {self.options.settle_timeout:g}s while the head turned back; "
                        f"check the PTZ ({cli_name()} move left) and that the video source is this camera"
                    )
                raise RuntimeError(
                    f"The image did not settle within {self.options.settle_timeout:g}s after the head moved "
                    f"(frame energy {detector.energy}); avoid flickering light or use --turn preset:WALL/PLAYERS"
                )

    def wait_quiet(self) -> None:
        """Block until the speaker queue (and its tail) is done."""
        deadline = self.clock() + QUIET_TIMEOUT_SECONDS
        while self.body.speaking():
            if self.clock() >= deadline:
                raise RuntimeError(f"The speaker did not finish within {QUIET_TIMEOUT_SECONDS:g}s")
            self.wait_seconds(QUIET_POLL_SECONDS)

    def sleep_until(self, deadline: float) -> None:
        remaining = deadline - self.clock()
        if remaining > 0:
            self.wait_seconds(remaining)

    def check_stop(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise GameStopped()

    def wait_seconds(self, seconds: float) -> None:
        if self.cancel is None:
            self.sleep(seconds)
        elif self.cancel.wait(seconds):
            raise GameStopped()

    def close_replay(self) -> Optional[str]:
        entries = len(self.replay)
        if self.options.save_replay and entries:
            folder = str(self.replay.save(replay_folder()))
            self.emit("replay", saved=True, entries=entries, folder=folder)
            self.replay.clear()
            return folder
        self.replay.clear()
        self.emit("replay", saved=False, entries=entries, folder=None)
        return None
