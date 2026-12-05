"""Data-driven behavior rules: what the pet does when, validated against the active persona.

behaviors.json holds {"rules": [rule, ...], "sequences": {name: [step, ...]}}. A
behaviors.json in the bridge home replaces packaged rules and sequences with the same
name and adds new ones. A rule:

  name            unique, lowercase-with-dashes
  description     optional text shown by behavior-list
  on              an event kind, a list of event kinds, or "tick" (about once per second)
  states          engine states where it may fire (default ["idle", "attentive"])
  kind            responsive (default): every persona
                  lively: only personas with "ambient": true
                  ambient: idle life; lively personas only, never during quiet hours
  when            optional guards, all of which must hold:
                    min / max      mood thresholds, e.g. {"boredom": 0.6}
                    conditions     sensed conditions, e.g. {"dark": true, "present": false}
                    min_duration   seconds the current state and the listed conditions have held
                    time           local time window "HH:MM-HH:MM" (may wrap midnight)
                    quiet_hours    true/false: only inside/outside OPTICNERVE_QUIET_HOURS
                    match          event data that must match, e.g. {"side": "left"}
                    probability    chance in (0, 1] per evaluation (seeded random)
  cooldown_s      seconds before it may fire again, or [min, max] drawn at random
  cooldown_group  rules in one group share one cooldown
  priority        0..100; a running behavior is preempted (between steps) only by a higher one
  actions         steps, each exactly one of:
                    {"express": emotion} {"gesture": name} {"sound": name} {"phrase": name}
                    {"say": text} {"wait": seconds} {"wait_until_not": condition, "timeout": s}
                    {"sleep": true} {"wake": true} {"set_state": "idle" | "attentive"}
                  plus optional "only": "lively" | "calm" (not on sleep and wake steps) to keep a
                  step for personas with or without ambient life. wait_until_not ends the behavior
                  early when the condition clears (the clearing event usually has its own rule) and
                  goes on after the timeout. An express step's emotion must map to an existing sound
                  and a gesture that returns home (not fall-asleep / wake-up).
                  say text may use {pet} (the pet's name) and {owner} (the name of the enrolled owner,
                  "people add NAME --role owner"); a step that uses {owner} is skipped while nobody is.

A sequence (e.g. "hatch") is a list of express, gesture, sound, phrase, say and wait steps
that must end with the head home: a wake-up after every fall-asleep.

A persona.json may add {"behaviors": {"disabled": [rule names], "weights": {rule: factor}}};
weights multiply the rule's probability (capped at 1).
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .. import paths
from ..config import QUIET_HOURS_RE, Config
from ..errors import ConfigError
from ..gestures import NET_ZERO_TOLERANCE, load_gestures, net_displacement
from ..personas import NAME_RE, Emotion, Persona, active_persona
from .mood import MOODS, MoodState
from .senses import EVENT_KINDS, Event

BEHAVIORS_FILE = "behaviors.json"
TICK = "tick"
TRIGGERS = EVENT_KINDS + (TICK,)
STATES = ("idle", "attentive", "sleeping", "paused")
RULE_STATES = ("idle", "attentive", "sleeping")
SETTABLE_STATES = ("idle", "attentive")
DEFAULT_STATES = ("idle", "attentive")
RULE_KINDS = ("responsive", "lively", "ambient")
STYLES = ("lively", "calm")
# Sensed conditions: (event that sets it, event that clears it).
CONDITIONS: Dict[str, Tuple[str, str]] = {
    "lens_blocked": ("lens_blocked", "lens_clear"),
    "dark": ("dark", "light"),
    "motion": ("motion_start", "motion_stop"),
    "present": ("person_arrived", "room_empty"),
}
ACTIONS = ("express", "gesture", "sound", "phrase", "say", "wait", "wait_until_not", "sleep", "wake", "set_state")
SEQUENCE_ACTIONS = ("express", "gesture", "sound", "phrase", "say", "wait")
STEP_MODIFIERS = ("timeout", "only")
MOTION_ACTIONS = ("express", "gesture")
# The only gestures allowed to leave the head displaced: they always come in this pair.
POSTURE_GESTURES = {"fall-asleep": "down", "wake-up": "up"}
RULE_KEYS = {"name", "description", "on", "states", "kind", "when", "cooldown_s", "cooldown_group", "priority", "actions"}
WHEN_KEYS = {"min", "max", "conditions", "min_duration", "time", "quiet_hours", "match", "probability"}
PERSONA_BEHAVIOR_KEYS = {"disabled", "weights"}
PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
SAY_PLACEHOLDERS = ("owner", "pet")
MAX_WAIT_SECONDS = 600.0
MAX_PRIORITY = 100


@dataclass(frozen=True)
class Step:
    action: str
    value: Any
    timeout: Optional[float] = None
    only: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {self.action: self.value}
        if self.timeout is not None:
            data["timeout"] = self.timeout
        if self.only is not None:
            data["only"] = self.only
        return data


@dataclass(frozen=True)
class When:
    minimum: Mapping[str, float] = field(default_factory=dict)
    maximum: Mapping[str, float] = field(default_factory=dict)
    conditions: Mapping[str, bool] = field(default_factory=dict)
    min_duration: float = 0.0
    time: Optional[Tuple[int, int]] = None
    quiet_hours: Optional[bool] = None
    match: Mapping[str, Any] = field(default_factory=dict)
    probability: float = 1.0

    def as_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        if self.minimum:
            data["min"] = dict(self.minimum)
        if self.maximum:
            data["max"] = dict(self.maximum)
        if self.conditions:
            data["conditions"] = dict(self.conditions)
        if self.min_duration:
            data["min_duration"] = self.min_duration
        if self.time is not None:
            data["time"] = format_window(self.time)
        if self.quiet_hours is not None:
            data["quiet_hours"] = self.quiet_hours
        if self.match:
            data["match"] = dict(self.match)
        if self.probability < 1.0:
            data["probability"] = round(self.probability, 4)
        return data


@dataclass(frozen=True)
class Rule:
    name: str
    on: Tuple[str, ...]
    actions: Tuple[Step, ...]
    states: Tuple[str, ...] = DEFAULT_STATES
    kind: str = "responsive"
    when: When = When()
    cooldown: Tuple[float, float] = (0.0, 0.0)
    cooldown_group: Optional[str] = None
    priority: int = 50
    description: str = ""

    @property
    def cooldown_key(self) -> str:
        return self.cooldown_group or self.name

    @property
    def is_tick(self) -> bool:
        return self.on == (TICK,)

    def public_dict(self) -> Dict[str, Any]:
        low, high = self.cooldown
        return {
            "name": self.name,
            "description": self.description,
            "on": list(self.on),
            "states": list(self.states),
            "kind": self.kind,
            "priority": self.priority,
            "cooldown_s": low if low == high else [low, high],
            "cooldown_group": self.cooldown_group,
            "when": self.when.as_dict(),
            "actions": [step.as_dict() for step in self.actions],
        }


@dataclass(frozen=True)
class RuleSet:
    persona: str
    lively: bool
    rules: Tuple[Rule, ...]
    disabled: Tuple[str, ...]
    sequences: Mapping[str, Tuple[Step, ...]]
    sources: Tuple[str, ...]

    def rule(self, name: str) -> Rule:
        for rule in self.rules:
            if rule.name == name:
                return rule
        raise ConfigError(f"Unknown behavior rule: {name}. Active: {', '.join(r.name for r in self.rules) or '(none)'}")

    def sequence(self, name: str) -> Tuple[Step, ...]:
        if name not in self.sequences:
            raise ConfigError(f"Unknown behavior sequence: {name}. Available: {', '.join(sorted(self.sequences)) or '(none)'}")
        return self.sequences[name]

    def public_dict(self) -> Dict[str, Any]:
        return {
            "persona": self.persona,
            "style": "lively" if self.lively else "calm",
            "sources": list(self.sources),
            "disabled": list(self.disabled),
            "rules": [rule.public_dict() for rule in self.rules],
        }


# ---------------------------------------------------------------------------
# Time windows


def parse_window(text: Any, where: str) -> Tuple[int, int]:
    match = QUIET_HOURS_RE.fullmatch(text) if isinstance(text, str) else None
    if not match:
        raise ConfigError(f"{where}: time must look like 07:00-11:00; got {text!r}")
    start = int(match.group(1)) * 60 + int(match.group(2))
    end = int(match.group(3)) * 60 + int(match.group(4))
    if start == end:
        raise ConfigError(f"{where}: time window start and end must differ; got {text!r}")
    return start, end


def format_window(window: Tuple[int, int]) -> str:
    start, end = window
    return f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"


def time_in_window(minute_of_day: int, window: Optional[Tuple[int, int]]) -> bool:
    """True when the minute falls in [start, end); windows with start > end wrap past midnight."""
    if window is None:
        return False
    start, end = window
    if start < end:
        return start <= minute_of_day < end
    return minute_of_day >= start or minute_of_day < end


# ---------------------------------------------------------------------------
# Validation


def _is_number(value: Any) -> bool:
    # json.loads accepts NaN, which passes every range check below (all comparisons are false).
    if isinstance(value, float):
        return not math.isnan(value)
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: Any, where: str, low: float, high: float, *, low_open: bool = False) -> float:
    if not _is_number(value) or value > high or value < low or (low_open and value == low):
        bound = "(" if low_open else "["
        raise ConfigError(f"{where} must be a number in {bound}{low:g}, {high:g}]; got {value!r}")
    return float(value)


def _name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not NAME_RE.fullmatch(value):
        raise ConfigError(f"{where} must be lowercase words joined by dashes; got {value!r}")
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: Set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"{where} has unknown keys: {', '.join(unknown)}. Allowed: {', '.join(sorted(allowed))}")


@dataclass(frozen=True)
class _Catalog:
    """Everything a rule may refer to that does not depend on the persona."""

    gestures: Mapping[str, Tuple[float, float]]
    sounds: Tuple[str, ...]

    def returns_home(self, gesture: str) -> bool:
        pan, tilt = self.gestures[gesture]
        return abs(pan) <= NET_ZERO_TOLERANCE and abs(tilt) <= NET_ZERO_TOLERANCE


def _catalog() -> _Catalog:
    from ..sounds import SOUND_NAMES

    return _Catalog(gestures={name: net_displacement(spec) for name, spec in load_gestures().items()}, sounds=SOUND_NAMES)


def _check_placeholders(text: str, where: str) -> None:
    allowed = ", ".join("{" + name + "}" for name in SAY_PLACEHOLDERS)
    unknown = sorted({name for name in PLACEHOLDER_RE.findall(text) if name not in SAY_PLACEHOLDERS})
    if unknown:
        raise ConfigError(f"{where}: unknown placeholder {{{unknown[0]}}} in say text. Allowed: {allowed}")
    rest = PLACEHOLDER_RE.sub("", text)
    if "{" in rest or "}" in rest:
        raise ConfigError(f"{where}: unbalanced braces in say text {text!r}. Allowed placeholders: {allowed}")


def parse_step(raw: Any, where: str, catalog: _Catalog, allowed_actions: Sequence[str] = ACTIONS) -> Step:
    if not isinstance(raw, dict):
        raise ConfigError(f'{where} must be an object like {{"gesture": "yes"}}; got {raw!r}')
    _reject_unknown(raw, set(allowed_actions) | set(STEP_MODIFIERS), where)
    actions = [key for key in raw if key in allowed_actions]
    if len(actions) != 1:
        raise ConfigError(f"{where} needs exactly one action ({', '.join(allowed_actions)}); got {sorted(raw)}")
    action = actions[0]
    value = raw[action]
    only = raw.get("only")
    if only is not None and only not in STYLES:
        raise ConfigError(f"{where}: 'only' must be one of: {', '.join(STYLES)}; got {only!r}")
    if only is not None and action in ("sleep", "wake"):
        # Dropping one for a style would leave a rule that changes state without leaving (or entering) sleep.
        raise ConfigError(
            f"{where}: a {action} step cannot have 'only'; use the rule's kind, or disable the rule per persona "
            "in persona.json behaviors.disabled"
        )
    timeout: Optional[float] = None
    if "timeout" in raw and action != "wait_until_not":
        raise ConfigError(f"{where}: 'timeout' only applies to wait_until_not")
    if action in ("express", "phrase", "say"):
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where}: {action} needs a non-empty string; got {value!r}")
        value = value.strip()
        if action == "say":
            _check_placeholders(value, where)
    elif action == "gesture":
        if value not in catalog.gestures:
            raise ConfigError(f"{where}: unknown gesture {value!r}. Available: {', '.join(sorted(catalog.gestures))}")
        if value not in POSTURE_GESTURES and not catalog.returns_home(value):
            raise ConfigError(
                f"{where}: gesture {value!r} does not return the head home; the pet only uses gestures with zero net "
                f"displacement (plus the {' / '.join(POSTURE_GESTURES)} pair)"
            )
    elif action == "sound":
        if value not in catalog.sounds:
            raise ConfigError(f"{where}: unknown sound {value!r}. Available: {', '.join(catalog.sounds)}")
    elif action == "wait":
        value = _number(value, f"{where}: wait", 0.0, MAX_WAIT_SECONDS, low_open=True)
    elif action == "wait_until_not":
        if value not in CONDITIONS:
            raise ConfigError(f"{where}: wait_until_not needs a condition ({', '.join(CONDITIONS)}); got {value!r}")
        if "timeout" not in raw:
            raise ConfigError(f"{where}: wait_until_not needs a 'timeout' in seconds")
        timeout = _number(raw["timeout"], f"{where}: timeout", 0.0, MAX_WAIT_SECONDS, low_open=True)
    elif action in ("sleep", "wake"):
        if value is not True:
            raise ConfigError(f"{where}: {action} must be true; got {value!r}")
    elif action == "set_state":
        if value not in SETTABLE_STATES:
            raise ConfigError(f"{where}: set_state must be one of: {', '.join(SETTABLE_STATES)}; got {value!r}")
    return Step(action=action, value=value, timeout=timeout, only=only)


def _parse_mood_thresholds(raw: Any, where: str) -> Dict[str, float]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be an object of mood thresholds ({', '.join(MOODS)})")
    _reject_unknown(raw, set(MOODS), where)
    return {name: _number(value, f"{where}.{name}", 0.0, 1.0) for name, value in raw.items()}


def parse_when(raw: Any, where: str, is_tick: bool) -> When:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be an object")
    _reject_unknown(raw, WHEN_KEYS, where)
    conditions = raw.get("conditions", {})
    if not isinstance(conditions, dict):
        raise ConfigError(f'{where}.conditions must be an object like {{"dark": true}}')
    _reject_unknown(conditions, set(CONDITIONS), f"{where}.conditions")
    for name, value in conditions.items():
        if not isinstance(value, bool):
            raise ConfigError(f"{where}.conditions.{name} must be true or false; got {value!r}")
    match = raw.get("match", {})
    if not isinstance(match, dict) or not all(isinstance(v, (str, int, float, bool)) for v in match.values()):
        raise ConfigError(f"{where}.match must be an object of plain values")
    if match and is_tick:
        raise ConfigError(f"{where}.match needs an event trigger; tick rules have no event data")
    quiet = raw.get("quiet_hours")
    if quiet is not None and not isinstance(quiet, bool):
        raise ConfigError(f"{where}.quiet_hours must be true or false; got {quiet!r}")
    return When(
        minimum=_parse_mood_thresholds(raw.get("min", {}), f"{where}.min"),
        maximum=_parse_mood_thresholds(raw.get("max", {}), f"{where}.max"),
        conditions=dict(conditions),
        min_duration=_number(raw.get("min_duration", 0.0), f"{where}.min_duration", 0.0, 7 * 86400.0),
        time=parse_window(raw["time"], f"{where}.time") if "time" in raw else None,
        quiet_hours=quiet,
        match=dict(match),
        probability=_number(raw.get("probability", 1.0), f"{where}.probability", 0.0, 1.0, low_open=True),
    )


def _parse_cooldown(raw: Any, where: str) -> Tuple[float, float]:
    if _is_number(raw):
        value = _number(raw, where, 0.0, 7 * 86400.0)
        return value, value
    if isinstance(raw, list) and len(raw) == 2:
        low = _number(raw[0], where, 0.0, 7 * 86400.0)
        high = _number(raw[1], where, 0.0, 7 * 86400.0)
        if low > high:
            raise ConfigError(f"{where} range must be [min, max] with min <= max; got {raw!r}")
        return low, high
    raise ConfigError(f"{where} must be seconds or a [min, max] range; got {raw!r}")


def parse_rule(raw: Any, index: int, catalog: _Catalog) -> Rule:
    if not isinstance(raw, dict):
        raise ConfigError(f"Behavior rule #{index} must be an object")
    name = _name(raw.get("name"), f"Behavior rule #{index} name")
    where = f"Behavior rule '{name}'"
    _reject_unknown(raw, RULE_KEYS, where)
    on_raw = raw.get("on")
    on = (on_raw,) if isinstance(on_raw, str) else tuple(on_raw) if isinstance(on_raw, list) else ()
    if not on or not all(isinstance(item, str) for item in on):
        raise ConfigError(f"{where}: 'on' must be an event kind, a list of kinds, or 'tick'")
    unknown = [item for item in on if item not in TRIGGERS]
    if unknown:
        raise ConfigError(f"{where}: unknown trigger {', '.join(unknown)}. Available: {', '.join(TRIGGERS)}")
    if TICK in on and len(on) > 1:
        raise ConfigError(f"{where}: 'tick' cannot be combined with event triggers")
    if len(set(on)) != len(on):
        raise ConfigError(f"{where}: 'on' lists a trigger twice")
    states_raw = raw.get("states", list(DEFAULT_STATES))
    if not isinstance(states_raw, list) or not states_raw or len(set(states_raw)) != len(states_raw):
        raise ConfigError(f"{where}: 'states' must be a non-empty list of distinct states ({', '.join(RULE_STATES)})")
    bad_states = [state for state in states_raw if state not in RULE_STATES]
    if bad_states:
        raise ConfigError(f"{where}: unknown state {bad_states[0]!r}. Available: {', '.join(RULE_STATES)}")
    kind = raw.get("kind", "responsive")
    if kind not in RULE_KINDS:
        raise ConfigError(f"{where}: kind must be one of: {', '.join(RULE_KINDS)}; got {kind!r}")
    priority = raw.get("priority", 50)
    if not isinstance(priority, int) or isinstance(priority, bool) or not 0 <= priority <= MAX_PRIORITY:
        raise ConfigError(f"{where}: priority must be an integer in 0..{MAX_PRIORITY}; got {priority!r}")
    group = raw.get("cooldown_group")
    if group is not None:
        _name(group, f"{where}: cooldown_group")
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ConfigError(f"{where}: description must be a string")
    actions_raw = raw.get("actions")
    if not isinstance(actions_raw, list) or not actions_raw:
        raise ConfigError(f"{where}: 'actions' must be a non-empty list of steps")
    actions = tuple(parse_step(step, f"{where} step {i + 1}", catalog) for i, step in enumerate(actions_raw))
    states = tuple(states_raw)
    _check_step_placement(where, actions, states)
    return Rule(
        name=name,
        on=on,
        actions=actions,
        states=states,
        kind=kind,
        when=parse_when(raw.get("when", {}), f"{where}: when", on == (TICK,)),
        cooldown=_parse_cooldown(raw.get("cooldown_s", 0.0), f"{where}: cooldown_s"),
        cooldown_group=group,
        priority=priority,
        description=description.strip(),
    )


def _check_step_placement(where: str, actions: Tuple[Step, ...], states: Tuple[str, ...]) -> None:
    for index, step in enumerate(actions):
        if step.action == "sleep":
            if "sleeping" in states:
                raise ConfigError(f"{where}: a sleep step needs a rule that fires while awake (remove 'sleeping' from states)")
            if index != len(actions) - 1:
                raise ConfigError(f"{where}: sleep must be the last step (privacy mode may silence the camera after it)")
        if step.action == "wake":
            if states != ("sleeping",):
                raise ConfigError(f'{where}: a wake step needs states ["sleeping"]')
            if index != 0:
                raise ConfigError(f"{where}: wake must be the first step (the camera may be in privacy mode until then)")
        if step.action == "set_state" and "sleeping" in states and not any(s.action == "wake" for s in actions[:index]):
            raise ConfigError(f"{where}: set_state while sleeping needs a wake step before it")


def _read_behavior_file(path: Path) -> Dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Behaviors file must be a JSON object: {path}")
    _reject_unknown({k: v for k, v in raw.items() if not k.startswith("_")}, {"rules", "sequences"}, f"Behaviors file {path}")
    rules = raw.get("rules", [])
    sequences = raw.get("sequences", {})
    if not isinstance(rules, list):
        raise ConfigError(f"'rules' must be a list in {path}")
    if not isinstance(sequences, dict):
        raise ConfigError(f"'sequences' must be an object in {path}")
    return {"rules": rules, "sequences": sequences}


def load_behavior_data() -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Packaged behaviors, with rules and sequences replaced or added by an optional file in the bridge home."""
    packaged = paths.data_file(BEHAVIORS_FILE)
    data = _read_behavior_file(packaged)
    sources = [str(packaged)]
    user_file = paths.user_override_file(BEHAVIORS_FILE)
    if user_file.exists():
        override = _read_behavior_file(user_file)
        names = [rule.get("name") if isinstance(rule, dict) else None for rule in override["rules"]]
        data["rules"] = [r for r in data["rules"] if not (isinstance(r, dict) and r.get("name") in names)] + override["rules"]
        data["sequences"] = {**data["sequences"], **override["sequences"]}
        sources.append(str(user_file))
    return data, tuple(sources)


def persona_behavior_settings(persona: Persona) -> Tuple[Tuple[str, ...], Dict[str, float]]:
    """The optional "behaviors" object of persona.json: disabled rule names and probability weights."""
    meta_path = persona.folder / "persona.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {meta_path}: {exc}") from exc
    raw = meta.get("behaviors", {}) if isinstance(meta, dict) else {}
    where = f"Persona '{persona.name}' behaviors ({meta_path})"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be an object")
    _reject_unknown(raw, PERSONA_BEHAVIOR_KEYS, where)
    disabled = raw.get("disabled", [])
    if not isinstance(disabled, list) or not all(isinstance(name, str) for name in disabled):
        raise ConfigError(f"{where}: 'disabled' must be a list of rule names")
    weights = raw.get("weights", {})
    if not isinstance(weights, dict):
        raise ConfigError(f"{where}: 'weights' must be an object of rule name -> factor")
    parsed = {name: _number(value, f"{where}: weight of '{name}'", 0.0, 100.0, low_open=True) for name, value in weights.items()}
    return tuple(disabled), parsed


def _steps_for_style(steps: Sequence[Step], lively: bool) -> Tuple[Step, ...]:
    style = "lively" if lively else "calm"
    return tuple(step for step in steps if step.only is None or step.only == style)


def _check_emotion(where: str, emotion: Emotion, persona: str, catalog: _Catalog) -> None:
    """An express step plays the emotion's gesture and sound, so they get the checks of gesture and sound steps."""
    about = f"{where}: emotion {emotion.name!r} of persona '{persona}'"
    if emotion.gesture not in catalog.gestures:
        raise ConfigError(f"{about} uses unknown gesture {emotion.gesture!r}. Available: {', '.join(sorted(catalog.gestures))}")
    if emotion.gesture in POSTURE_GESTURES:
        raise ConfigError(
            f"{about} uses {emotion.gesture!r}, which leaves the head displaced; the pet plays "
            f"{' / '.join(POSTURE_GESTURES)} only as gesture steps. Give the emotion another gesture in persona.json"
        )
    if not catalog.returns_home(emotion.gesture):
        raise ConfigError(
            f"{about} uses gesture {emotion.gesture!r}, which does not return the head home (zero net displacement); "
            "fix the gesture in gestures.json or give the emotion another one in persona.json"
        )
    if emotion.sound not in catalog.sounds:
        raise ConfigError(f"{about} uses unknown sound {emotion.sound!r}. Available: {', '.join(catalog.sounds)}")


def _check_persona_refs(
    where: str, steps: Sequence[Step], persona: str, emotions: Mapping[str, Emotion], phrases: Set[str], catalog: _Catalog
) -> None:
    for step in steps:
        if step.action == "express":
            if step.value not in emotions:
                raise ConfigError(
                    f"{where}: emotion {step.value!r} does not exist for persona '{persona}'. "
                    f'Available: {", ".join(sorted(emotions))}. Tag the step with "only" or disable the rule in persona.json'
                )
            _check_emotion(where, emotions[step.value], persona, catalog)
        if step.action == "phrase" and step.value not in phrases:
            raise ConfigError(f"{where}: phrase {step.value!r} does not exist for persona '{persona}'")


def _check_sequence_posture(where: str, steps: Sequence[Step], persona: str) -> None:
    """A sequence ends with the head home: every fall-asleep is followed by a wake-up, and no wake-up comes without one."""
    down = False
    for step in steps:
        posture = POSTURE_GESTURES.get(step.value) if step.action == "gesture" else None
        if posture is not None and (posture == "down") == down:
            problem = "has a second fall-asleep before a wake-up" if down else "has a wake-up without a fall-asleep before it"
            raise ConfigError(f"{where} (persona '{persona}') {problem}")
        if posture is not None:
            down = posture == "down"
    if down:
        raise ConfigError(f"{where} (persona '{persona}') ends with the head down: add a wake-up gesture after fall-asleep")


def build_ruleset(
    data: Mapping[str, Any],
    *,
    persona: str,
    lively: bool,
    emotions: Mapping[str, Emotion],
    phrases: Set[str],
    disabled: Sequence[str] = (),
    weights: Optional[Mapping[str, float]] = None,
    sources: Tuple[str, ...] = (),
    idle_life: bool = True,
) -> RuleSet:
    """Validate every rule, then keep the ones active for this persona (failing on any dangling reference);
    without ``idle_life`` the ambient rules are left out too."""
    catalog = _catalog()
    parsed = [parse_rule(raw, index + 1, catalog) for index, raw in enumerate(data.get("rules", []))]
    names = [rule.name for rule in parsed]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ConfigError(f"Behavior rules must have unique names; duplicated: {', '.join(duplicates)}")
    for label, listed in (("disabled", list(disabled)), ("weights", list(weights or {}))):
        unknown = [name for name in listed if name not in names]
        if unknown:
            raise ConfigError(f"Persona '{persona}' behaviors.{label} names unknown rules: {', '.join(unknown)}")

    def left_out(rule: Rule) -> bool:
        return (rule.kind in ("lively", "ambient") and not lively) or (rule.kind == "ambient" and not idle_life)

    active: List[Rule] = []
    for rule in parsed:
        if rule.name in disabled or left_out(rule):
            continue
        where = f"Behavior rule '{rule.name}'"
        steps = _steps_for_style(rule.actions, lively)
        if not steps:
            raise ConfigError(
                f"{where} has no actions left for persona '{persona}' (every step is 'only' for the other style); "
                "disable it in persona.json behaviors.disabled"
            )
        _check_persona_refs(where, steps, persona, emotions, phrases, catalog)
        probability = min(1.0, rule.when.probability * (weights or {}).get(rule.name, 1.0))
        active.append(replace(rule, actions=steps, when=replace(rule.when, probability=probability)))
    sequences: Dict[str, Tuple[Step, ...]] = {}
    for name, raw_steps in data.get("sequences", {}).items():
        where = f"Behavior sequence '{_name(name, 'Behavior sequence name')}'"
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ConfigError(f"{where} must be a non-empty list of steps")
        steps = tuple(parse_step(step, f"{where} step {i + 1}", catalog, SEQUENCE_ACTIONS) for i, step in enumerate(raw_steps))
        selected = _steps_for_style(steps, lively)
        _check_persona_refs(where, selected, persona, emotions, phrases, catalog)
        _check_sequence_posture(where, selected, persona)
        sequences[name] = selected
    return RuleSet(
        persona=persona,
        lively=lively,
        rules=tuple(active),
        disabled=tuple(sorted(set(disabled) | {r.name for r in parsed if left_out(r)})),
        sequences=sequences,
        sources=sources,
    )


def load_rules(config: Config, idle_life: bool = True) -> RuleSet:
    """The packaged (and user) behaviors validated against the active persona and language. Without
    ``idle_life`` ('live --discreet') the ambient rules are left out: the pet reacts but does not fidget."""
    persona = active_persona(config)
    data, sources = load_behavior_data()
    disabled, weights = persona_behavior_settings(persona)
    return build_ruleset(
        data,
        persona=persona.name,
        lively=persona.ambient,
        idle_life=idle_life,
        emotions=persona.emotions,
        phrases=set(persona.phrases(config.language)),
        disabled=disabled,
        weights=weights,
        sources=sources,
    )


# ---------------------------------------------------------------------------
# Arbitration


@dataclass(frozen=True)
class Situation:
    """What a rule's guards look at: the engine's state, sensed conditions, mood and the time."""

    now: float
    state: str
    state_since: float
    conditions: Mapping[str, bool]
    condition_since: Mapping[str, float]
    mood: MoodState
    minute_of_day: int
    quiet: bool
    event: Optional[Event] = None


def rule_applies(rule: Rule, situation: Situation) -> bool:
    """Every guard except cooldown and probability."""
    if situation.state not in rule.states:
        return False
    if rule.kind == "ambient" and situation.quiet:
        return False
    when = rule.when
    for name, threshold in when.minimum.items():
        if getattr(situation.mood, name) < threshold:
            return False
    for name, threshold in when.maximum.items():
        if getattr(situation.mood, name) > threshold:
            return False
    for name, wanted in when.conditions.items():
        if bool(situation.conditions.get(name, False)) != wanted:
            return False
    if when.min_duration > 0:
        held_since = max([situation.state_since] + [situation.condition_since.get(name, 0.0) for name in when.conditions])
        if situation.now - held_since < when.min_duration:
            return False
    if when.time is not None and not time_in_window(situation.minute_of_day, when.time):
        return False
    if when.quiet_hours is not None and situation.quiet != when.quiet_hours:
        return False
    if when.match:
        if situation.event is None:
            return False
        for key, value in when.match.items():
            if situation.event.data.get(key) != value:
                return False
    return True


class Arbiter:
    """Picks at most one rule per trigger: highest priority first (ties in seeded random order),
    skipping rules that are cooling down, whose guards fail or whose probability roll fails."""

    def __init__(self, rules: Sequence[Rule], rng: random.Random):
        self.rules = tuple(rules)
        self._rng = rng
        self._ready_at: Dict[str, float] = {}

    def arm_initial(self, now: float) -> None:
        """Random idle life (ambient tick rules with a probability) starts at a random point of its cooldown,
        so it does not all fire at once. A cooldown group shared with any other rule is never pre-armed."""
        groups: Dict[str, List[Rule]] = {}
        for rule in self.rules:
            groups.setdefault(rule.cooldown_key, []).append(rule)
        for key, members in groups.items():
            if all(r.kind == "ambient" and r.is_tick and r.when.probability < 1.0 for r in members):
                longest = max(r.cooldown[1] for r in members)
                if longest > 0:
                    self._ready_at[key] = now + self._rng.uniform(0.0, longest)

    def ready_at(self, rule: Rule) -> float:
        return self._ready_at.get(rule.cooldown_key, float("-inf"))

    def choose(self, trigger: str, situation: Situation, above_priority: Optional[int] = None) -> Optional[Rule]:
        candidates = [
            rule
            for rule in self.rules
            if trigger in rule.on
            and (above_priority is None or rule.priority > above_priority)
            and situation.now >= self.ready_at(rule)
            and rule_applies(rule, situation)
        ]
        for priority in sorted({rule.priority for rule in candidates}, reverse=True):
            tier = [rule for rule in candidates if rule.priority == priority]
            if len(tier) > 1:
                self._rng.shuffle(tier)
            for rule in tier:
                if rule.when.probability >= 1.0 or self._rng.random() < rule.when.probability:
                    return rule
        return None

    def arm(self, rule: Rule, now: float) -> float:
        low, high = rule.cooldown
        duration = low if low == high else self._rng.uniform(low, high)
        self._ready_at[rule.cooldown_key] = now + duration
        return duration
