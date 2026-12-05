"""Horizontal directions for a gimbal with stops: clock hours or turns, counted from the lens, the speaker or the body.

Pan grows to the right, 0 is the Pocket's front (lens away from its screen) and 180 its selfie side. The Pocket 3
cannot turn a full circle: past each stop lies a blind sector the lens can never point at. A direction there has
no route; any other direction has exactly one, which may be the long way round. A turn with a side that ends in
the blind sector goes as far as an aim can that way.
"""

from __future__ import annotations

import math

from ..errors import ConfigError

CLOCK_DEGREES = 30
# Who counts the clock or the turn: the lens where it points now, the person facing the lens, or the Pocket's body.
WHOSE = ("camera", "speaker", "pocket")
# A request this close past a stop points at the stop: the phone itself settles within half a degree.
STOP_TOLERANCE_DEGREES = 1.0
# Within this of the current direction the camera is already there.
ALREADY_THERE_DEGREES = 0.5
TURN_ARGUMENTS = frozenset({"clock", "degrees", "whose", "look_after"})


def pan_range(state: dict) -> tuple[float, float]:
    """The pan stops the phone reports with every camera_status, around the Pocket's own center."""
    value = state.get("pan_range_degrees")
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) for item in value)
        or not value[0] < 0 < value[1]
    ):
        raise RuntimeError("The phone did not report the Pocket's pan range")
    return float(value[0]), float(value[1])


def current_angles(state: dict) -> tuple[float, float]:
    angles = tuple(state.get(key) for key in ("pan_degrees", "tilt_degrees"))
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) for item in angles):
        raise RuntimeError("The phone did not report where the camera points")
    return float(angles[0]), float(angles[1])


def turn_request(args: dict) -> dict:
    """The arguments of a turn, checked before the camera is asked anything. A realtime model may send the ones it
    leaves out as null."""
    if set(args) - TURN_ARGUMENTS:
        raise ConfigError("camera_turn takes either clock or degrees, an optional whose, and look_after")
    given = {key: value for key, value in args.items() if value is not None}
    requested_direction(0.0, given)
    return given


def requested_direction(current: float, args: dict) -> float:
    """The pan direction asked for (any multiple of 360 degrees away), from clock or degrees and whose frame."""
    if set(args) - TURN_ARGUMENTS or ("clock" in args) == ("degrees" in args):
        raise ConfigError("camera_turn takes either clock or degrees, an optional whose, and look_after")
    whose = args.get("whose", "camera")
    if whose not in WHOSE:
        raise ConfigError(f"whose must be one of {', '.join(WHOSE)}")
    if "clock" in args:
        clock = args["clock"]
        if type(clock) is not int or not 1 <= clock <= 12:
            raise ConfigError("clock must be a whole hour from 1 to 12")
        offset = clock % 12 * CLOCK_DEGREES
        # The speaker faces the lens: their 12 is behind the camera, their 3 (right) is the lens's left.
        return {"camera": current + offset, "speaker": current + 180 + offset, "pocket": offset}[whose]
    degrees = args["degrees"]
    if isinstance(degrees, bool) or not isinstance(degrees, (int, float)) or not math.isfinite(degrees):
        raise ConfigError("degrees must be a number")
    # A whole turn from the lens or the speaker would end where it started: the stops never let it go round.
    if abs(degrees) > 360 or (whose != "pocket" and abs(degrees) == 360):
        raise ConfigError("degrees must be less than a whole turn: the gimbal has stops, it cannot spin round")
    # Toward the speaker's right is toward the lens's left; for the body, degrees name the direction itself.
    return {"camera": current + degrees, "speaker": current - degrees, "pocket": degrees}[whose]


def _side(travel: float) -> str:
    return "right" if travel > 0 else "left"


def apart(first: float, second: float) -> float:
    """The angle between two directions, at most 180 degrees."""
    return abs((first - second + 180) % 360 - 180)


def turn_side(current: float, args: dict) -> str | None:
    """The side of a turn asked in degrees from the lens or the speaker ('a bit more to the left'), or None for a
    named direction. Half a circle or more has no side: turning round may go either way."""
    if "degrees" not in args or args.get("whose", "camera") == "pocket":
        return None
    travel = requested_direction(current, args) - current
    return _side(travel) if 0 < abs(travel) < 180 else None


def plan_turn(current: float, direction: float, low: float, high: float) -> dict:
    """Where to aim for that direction, or why the lens cannot point there and the nearest it can."""
    candidates = [direction + 360 * turns for turns in range(-3, 4)]
    reachable = [pan for pan in candidates if low - STOP_TOLERANCE_DEGREES <= pan <= high + STOP_TOLERANCE_DEGREES]
    if reachable:
        target = min(max(min(reachable, key=lambda pan: abs(pan - current)), low), high)
        travel = target - current
        return {
            "reachable": True,
            "pan_degrees": round(target, 1),
            "turn": _side(travel),
            "travel_degrees": round(abs(travel), 1),
            "already_there": abs(travel) <= ALREADY_THERE_DEGREES,
            # The short way round crosses a stop: the gimbal turns the other way, through more than half a circle.
            "long_way_round": abs(travel) > 180,
        }

    def option(stop: float, name: str) -> dict:
        travel = stop - current
        return {
            "stop": name,
            "pan_degrees": round(stop, 1),
            "misses_by_degrees": round(apart(direction, stop), 1),
            "turn": _side(travel) if abs(travel) > ALREADY_THERE_DEGREES else "none, already there",
            "travel_degrees": round(abs(travel), 1),
        }

    options = sorted((option(low, "left stop"), option(high, "right stop")), key=lambda item: item["misses_by_degrees"])
    return {"reachable": False, "options": options}


def pocket_side(pan: float) -> str:
    """Which side of the Pocket's body the lens faces, for answers in words."""
    angle = (pan + 180) % 360 - 180
    if abs(angle) <= 30:
        return "front"
    if abs(angle) >= 150:
        return "selfie side"
    return "right" if angle > 0 else "left"


def past_stop(direction: str, pan: float, low: float, high: float) -> dict | None:
    """After a horizontal step stopped at a stop: what lies past it and how to look beyond it the other way round."""
    if direction not in ("left", "right") or high - low >= 360:
        return None
    at_low = direction == "left"
    far = high if at_low else low
    return {
        "stop": "left stop" if at_low else "right stop",
        "blind_degrees_past_stop": round(low + 360 - high, 1),
        "far_side": {
            "camera_turn": {"whose": "pocket", "degrees": far},
            "travel_degrees": round(abs(far - pan), 1),
            "turn": "right" if at_low else "left",
        },
    }
