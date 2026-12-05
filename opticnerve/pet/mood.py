"""Four mood scalars in [0, 1] that drift toward baselines and react to events.

  energy   drops slowly while awake (faster at night) and after play; sleep restores it
  boredom  grows while nothing happens, drops with interaction; sleep resets it
  social   grows with people, faces and voices; fades back to a low baseline
  arousal  spikes with loud or sudden events and calms down within seconds

Everything is a pure function of the previous state and the elapsed time, so the
engine (and tests) inject the clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict

MOODS = ("energy", "boredom", "social", "arousal")

# (target, time constant in seconds) per regime.
ENERGY_AWAKE = (0.3, 8 * 3600.0)
ENERGY_NIGHT = (0.0, 2 * 3600.0)
ENERGY_SLEEPING = (1.0, 3600.0)
BOREDOM_AWAKE = (1.0, 1200.0)
BOREDOM_SLEEPING = (0.0, 600.0)
SOCIAL = (0.2, 900.0)
AROUSAL_AWAKE = (0.1, 20.0)
AROUSAL_SLEEPING = (0.0, 20.0)

EVENT_IMPULSES: Dict[str, Dict[str, float]] = {
    "person_arrived": {"social": 0.4, "boredom": -0.6, "arousal": 0.2},
    "face_close": {"social": 0.3, "boredom": -0.4, "arousal": 0.2},
    "voice_activity": {"social": 0.15, "boredom": -0.25, "arousal": 0.1},
    "motion_start": {"boredom": -0.15, "arousal": 0.05},
    "motion_edge": {"boredom": -0.05, "arousal": 0.1},
    "loud_noise": {"arousal": 0.6, "boredom": -0.2},
    "light_flash": {"arousal": 0.4, "boredom": -0.1},
    "lens_blocked": {"arousal": 0.4, "boredom": -0.3, "social": 0.1},
    "room_empty": {"social": -0.2},
    "wake_request": {"arousal": 0.2, "social": 0.1},
}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def approach(value: float, target: float, tau: float, dt: float) -> float:
    """Exponential decay of ``value`` toward ``target`` with time constant ``tau`` over ``dt`` seconds."""
    if dt <= 0:
        return value
    return target + (value - target) * math.exp(-dt / tau)


@dataclass(frozen=True)
class MoodState:
    energy: float = 0.8
    boredom: float = 0.0
    social: float = 0.3
    arousal: float = 0.1

    def as_dict(self) -> Dict[str, float]:
        return {name: round(getattr(self, name), 3) for name in MOODS}


def decay(state: MoodState, dt: float, *, sleeping: bool, night: bool) -> MoodState:
    if sleeping:
        energy_target, boredom_target, arousal_target = ENERGY_SLEEPING, BOREDOM_SLEEPING, AROUSAL_SLEEPING
    else:
        energy_target = ENERGY_NIGHT if night else ENERGY_AWAKE
        boredom_target, arousal_target = BOREDOM_AWAKE, AROUSAL_AWAKE
    return MoodState(
        energy=approach(state.energy, *energy_target, dt),
        boredom=approach(state.boredom, *boredom_target, dt),
        social=approach(state.social, *SOCIAL, dt),
        arousal=approach(state.arousal, *arousal_target, dt),
    )


def impulse(state: MoodState, kind: str) -> MoodState:
    deltas = EVENT_IMPULSES.get(kind)
    if not deltas:
        return state
    return replace(state, **{name: clamp01(getattr(state, name) + delta) for name, delta in deltas.items()})


def spend_energy(state: MoodState, amount: float) -> MoodState:
    return replace(state, energy=clamp01(state.energy - amount))


class Mood:
    """Mutable holder of a MoodState with an injected notion of "now"."""

    def __init__(self, now: float, state: MoodState = MoodState()):
        self.state = state
        self._updated_at = now

    def advance(self, now: float, *, sleeping: bool, night: bool) -> MoodState:
        self.state = decay(self.state, now - self._updated_at, sleeping=sleeping, night=night)
        self._updated_at = max(self._updated_at, now)
        return self.state

    def apply(self, kind: str) -> MoodState:
        self.state = impulse(self.state, kind)
        return self.state

    def spend(self, amount: float) -> MoodState:
        self.state = spend_energy(self.state, amount)
        return self.state

    def snapshot(self) -> Dict[str, float]:
        return self.state.as_dict()
