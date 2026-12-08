"""Red Light, Green Light / "Un, dos, tres, pica pared".

Each round the pet turns away (pan, tilt or a saved ONVIF preset), says "green light"
and ticks while the players advance for a seeded random 2-5 s, chants "red light" and
turns back. Once the image settled (video time) and after a short grace period it
watches for 2-4 s: whoever keeps moving is caught (caught sound and line, a nod toward
their side and their position) and steps out of view. A player who reaches the camera
and covers the lens wins. The game ends after the last round, with a winner, or when
nobody is left.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..errors import ConfigError
from ..gestures import resolve_gesture_steps
from ..launcher import cli_name
from ..ptz import direction_vector
from .engine import BackgroundCall, GameController, GameOptions, draw_round_timing

DEFAULT_TURN_SECONDS = 2.5
# The turn back has to end, and the image settle, within the game's settle timeout (8 s):
# a longer pan failed every round with "the image did not settle". The other 2 s are for
# stream latency and the still frames the settle check needs.
MAX_TURN_SECONDS = GameOptions.settle_timeout - 2.0
TURN_SPEED = 1.0
TILT_AWAY_GESTURE = "fall-asleep"
TILT_BACK_GESTURE = "wake-up"
# Without visible motion, a preset view counts as reached after this much video.
PRESET_SETTLE_SECONDS = 3.0


class HeadTurn:
    """How the pet looks away from the players and back.

    ``head_blocks``: away() and back() return only once the head arrived; otherwise the
    video decides when the away view was reached."""

    mode = "turn"
    head_blocks = True

    def prepare(self, body: Any) -> Dict[str, Any]:
        """Point at the players before setup; ``moved`` tells whether the head is moving now."""
        return {"mode": self.mode, "moved": False}

    def away(self, body: Any) -> Dict[str, Any]:
        raise NotImplementedError

    def back(self, body: Any) -> Dict[str, Any]:
        raise NotImplementedError


class PanTurn(HeadTurn):
    """Pan right at full speed for ``seconds``, then left the same time (open loop)."""

    mode = "pan"

    def __init__(self, seconds: float = DEFAULT_TURN_SECONDS, speed: float = TURN_SPEED):
        if not 0.0 < seconds <= MAX_TURN_SECONDS:
            raise ConfigError(
                f"--turn-seconds must be in (0, {MAX_TURN_SECONDS:g}]: the head has to turn back and the image settle "
                f"within {GameOptions.settle_timeout:g} s; got {seconds:g}. For a wider turn save two presets and use "
                "--turn preset:WALL/PLAYERS"
            )
        direction_vector("right", speed)
        self.seconds = seconds
        self.speed = speed

    def away(self, body: Any) -> Dict[str, Any]:
        body.move("right", self.seconds, self.speed)
        return {"mode": self.mode, "direction": "right", "seconds": self.seconds, "speed": self.speed}

    def back(self, body: Any) -> Dict[str, Any]:
        body.move("left", self.seconds, self.speed)
        return {"mode": self.mode, "direction": "left", "seconds": self.seconds, "speed": self.speed}


class TiltTurn(HeadTurn):
    """Look down like falling asleep, then wake up and look back up."""

    mode = "tilt"

    def __init__(self) -> None:
        resolve_gesture_steps(TILT_AWAY_GESTURE, 1.0)
        resolve_gesture_steps(TILT_BACK_GESTURE, 1.0)

    def away(self, body: Any) -> Dict[str, Any]:
        body.gesture(TILT_AWAY_GESTURE)
        return {"mode": self.mode, "gesture": TILT_AWAY_GESTURE}

    def back(self, body: Any) -> Dict[str, Any]:
        body.gesture(TILT_BACK_GESTURE)
        return {"mode": self.mode, "gesture": TILT_BACK_GESTURE}


class PresetTurn(HeadTurn):
    """Two saved ONVIF presets: one facing a wall, one facing the players (most accurate).

    GotoPreset returns before the head arrives, so the settle detector decides when the
    players' view is back. With ``dry_run`` no PTZ command is sent."""

    mode = "preset"
    head_blocks = False

    def __init__(self, wall: str, players: str, dry_run: bool = False):
        if not wall.strip() or not players.strip():
            raise ConfigError("--turn preset needs two preset names: preset:WALL/PLAYERS")
        if wall.strip().lower() == players.strip().lower():
            raise ConfigError(f"--turn preset needs two different presets; got {wall!r} twice")
        self.wall = wall.strip()
        self.players = players.strip()
        self.dry_run = dry_run

    def prepare(self, body: Any) -> Dict[str, Any]:
        if self.dry_run:
            return {"mode": self.mode, "preset": self.players, "moved": False, "dry_run": True}
        saved = body.ptz.presets()
        known = {item["name"].strip().lower() for item in saved} | {item["token"].strip().lower() for item in saved}
        missing = [name for name in (self.wall, self.players) if name.lower() not in known]
        if missing:
            names = ", ".join(sorted(item["name"] or item["token"] for item in saved)) or "(none)"
            raise ConfigError(
                f"PTZ preset not found: {', '.join(missing)}. Saved presets: {names}. "
                f"Save one view facing a wall and one facing the players (Tapo app), then check: {cli_name()} preset-list"
            )
        return {"mode": self.mode, "preset": self.players, "token": body.ptz.goto_preset(self.players), "moved": True}

    def away(self, body: Any) -> Dict[str, Any]:
        return self._goto(body, self.wall)

    def back(self, body: Any) -> Dict[str, Any]:
        return self._goto(body, self.players)

    def _goto(self, body: Any, name: str) -> Dict[str, Any]:
        if self.dry_run:
            return {"mode": self.mode, "preset": name, "dry_run": True}
        return {"mode": self.mode, "preset": name, "token": body.ptz.goto_preset(name)}


def parse_turn(spec: str, seconds: Optional[float] = None, dry_run: bool = False) -> HeadTurn:
    """--turn pan | tilt | preset:WALL/PLAYERS; ``seconds`` (--turn-seconds) only applies to pan."""
    value = spec.strip()
    if value == "pan":
        return PanTurn(DEFAULT_TURN_SECONDS if seconds is None else seconds)
    if seconds is not None:
        raise ConfigError(f"--turn-seconds only applies to --turn pan; got --turn {spec}")
    if value == "tilt":
        return TiltTurn()
    if value.startswith("preset:"):
        wall, separator, players = value[len("preset:") :].partition("/")
        if not separator:
            raise ConfigError("--turn preset needs two saved ONVIF presets: preset:WALL/PLAYERS (see preset-list)")
        return PresetTurn(wall, players, dry_run=dry_run)
    raise ConfigError(f"Unknown --turn {spec!r}. Use pan, tilt or preset:WALL/PLAYERS")


class RedLightGame(GameController):
    game = "red-light"
    intro_phrase = "game-intro"
    uses_lens_cover = True

    def __init__(
        self, body: Any, detector: Any, options: Any, turn: HeadTurn, *, require_turn_motion: bool = True, **kwargs: Any
    ):
        super().__init__(body, detector, options, **kwargs)
        self.turn = turn
        # A recorded clip does not follow the virtual head, so dry runs cannot see it turn.
        self.require_turn_motion = require_turn_motion
        # The head looks away and no turn back was started yet: cleanup() turns it back.
        self._away = False

    def prepare_view(self) -> None:
        details = self.turn.prepare(self.body)
        self.emit("turn", view="players", **details)
        if details["moved"]:
            self.wait_settled(require_motion=False, min_seconds=PRESET_SETTLE_SECONDS)

    def cleanup(self) -> None:
        """Turn back to the players when the game ended while the head looked away (Ctrl-C or
        an error during the green light), so the next game does not start facing the wall."""
        if not self._away:
            return
        self._away = False
        self.emit("turn", round=self.round, view="players", cleanup=True, **self.head_call(self.turn.back, self.body))

    def play_round(self, number: int) -> bool:
        timing = draw_round_timing(self.rng, self.options)
        self.phase = "away"
        self.emit("turn", round=number, view="away", **self.turn_away())
        if not self.turn.head_blocks:
            # The head is still on its way: once the video shows the away view settled, the
            # turn back can no longer start on delayed frames of this trip.
            self.wait_settled(require_motion=False, min_seconds=PRESET_SETTLE_SECONDS)
        self.green_light(timing.wait)
        self.phase = "red-light"
        self.emit("red_light", round=number)
        self.body.phrase("red-light", wait=True)
        self.wait_quiet()
        anchor = self.turn_back()
        players, caught = self.judge_freeze(anchor, timing.observe)
        self.apply_round(players, caught)
        if self.remaining == 0:
            self.emit("nobody_left", round=number)
            return False
        if number < self.options.rounds:
            self.watch_between_rounds()
        return True

    def green_light(self, seconds: float) -> None:
        """Players move: the "green light" line, then a tick every tick_seconds while quiet."""
        self.phase = "green-light"
        start = self.clock()
        end = start + seconds
        self.emit("green_light", round=self.round, seconds=round(seconds, 3))
        self.body.phrase("green-light")
        next_tick = start + self.options.tick_seconds
        while True:
            self.sleep_until(min(next_tick, end))
            if self.clock() >= end:
                return
            if not self.body.speaking():
                self.body.sound("tick")
            next_tick += self.options.tick_seconds

    def turn_away(self) -> Dict[str, Any]:
        """Turn away in a worker that is always waited out, so a Ctrl-C never stops the head
        at an unknown offset; cleanup() turns back if the game then ends."""
        # Set first: a Ctrl-C right after the thread started still turns back (moves are serialized).
        self._away = True
        worker = BackgroundCall(lambda: self.turn.away(self.body))
        try:
            worker.finish()
        finally:
            # After a failed turn the head is somewhere unknown: never turn "back" from there.
            self._away = not worker.failed
        return worker.join()

    def turn_back(self) -> float:
        """Turn back in a worker thread while watching the video; returns the settle time."""
        self.phase = "turn-back"
        # From here on the head is on its way back; cleanup() never repeats a failed turn back.
        self._away = False
        worker = BackgroundCall(lambda: self.turn.back(self.body))
        try:
            anchor = self.wait_settled(worker, require_motion=self.require_turn_motion, check_lens=True)
        except BaseException:
            # Let the head finish (and its PTZ Stop go out) before the game unwinds.
            worker.finish()
            raise
        self.emit("turn", round=self.round, view="players", **worker.join())
        return anchor

    def watch_between_rounds(self) -> None:
        """Keep watching the players' view for a moment: a covered lens still wins."""
        self.phase = "between"
        if self.lens is not None:
            self.lens.reset()
        start: Optional[float] = None
        while True:
            timestamp, _ = self.next_frame(check_lens=True)
            start = timestamp if start is None else start
            if timestamp - start >= self.options.between_seconds:
                return
