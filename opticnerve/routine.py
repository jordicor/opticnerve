"""The local week of a place and the manual mode that lasts until its next switch."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from .errors import ConfigError
from .files import write_atomic
from .panel.control import MODES, PanelError
from .store import place_path

DAY = 1440
WEEK = 7 * DAY


def minute(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        raise PanelError("invalid", "Use a 24-hour time in HH:MM format.")
    return int(value[:2]) * 60 + int(value[3:])


def week_minutes(week):
    if not isinstance(week, dict) or set(week) != {"default", "blocks"}:
        raise PanelError("invalid", "A routine needs a default mode and weekly blocks.")
    if week["default"] not in MODES or not isinstance(week["blocks"], list):
        raise PanelError("invalid", "Invalid default mode or blocks.")
    minutes = [None] * WEEK
    for block in week["blocks"]:
        if not isinstance(block, dict) or set(block) != {"days", "start", "end", "mode"} or block["mode"] not in MODES:
            raise PanelError("invalid", "Invalid routine block.")
        start, end = minute(block["start"]), minute(block["end"])
        days = block["days"]
        if not isinstance(days, list) or not days or any(type(day) is not int or not 0 <= day <= 6 for day in days):
            raise PanelError("invalid", "Choose weekdays from 0 through 6.")
        for day in days:
            for offset in range((end - start) % DAY or DAY):
                index = (day * DAY + start + offset) % WEEK
                if minutes[index] is not None:
                    raise PanelError("invalid", "Routine blocks overlap.")
                minutes[index] = block["mode"]
    return tuple(mode or week["default"] for mode in minutes)


class Routine:
    """Called under the place control's lock. Absolute-minute traversal handles both DST transitions."""

    def __init__(self, config):
        self.path = place_path(config.place).with_name("routine.json")
        self.zone, self.now = config.time_zone, config.now
        self.week = {"default": "companion", "blocks": []}
        self.override = None
        if config.quiet_hours:
            start, end = [f"{m // 60:02}:{m % 60:02}" for m in config.quiet_hours]
            self.week["blocks"].append({"days": list(range(7)), "start": start, "end": end, "mode": "quiet"})
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.week, self.override = data["week"], data["override"]
                if self.override is not None:
                    mode, by, name, until = (self.override[k] for k in ("mode", "by", "name", "until"))
                    if (
                        type(self.override["boundary"]) is not bool
                        or mode not in MODES
                        or by not in ("person", "away")
                        or (name is not None and not isinstance(name, str))
                    ):
                        raise ValueError("Invalid override")
                    if until is not None and datetime.fromisoformat(until).utcoffset() is None:
                        raise ValueError("Missing UTC offset")
            self.minutes = week_minutes(self.week)
        except (KeyError, TypeError, ValueError, PanelError) as exc:
            raise ConfigError(f"Invalid place routine in {self.path}: {exc}") from exc
        self._cached = None

    def _save(self, week, override):
        data = json.dumps({"week": week, "override": override}, ensure_ascii=False, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, data.encode("utf-8"))
        self.week, self.override = week, override

    def replace(self, week):
        minutes = week_minutes(week)
        override = self.override
        if override and override["boundary"]:
            now = self.now()
            before, _ = self.scheduled(now)
            _, _, after, boundary = self._next(now.astimezone(timezone.utc), minutes)
            expired = override["until"] and datetime.fromisoformat(override["until"]) <= now
            override = None if expired or before != after else {**override, "until": boundary and boundary["at"]}
        self._save(week, override)
        self.minutes, self._cached = minutes, None

    def scheduled(self, now):
        utc = now.astimezone(timezone.utc)
        if self._cached:
            start, end, mode, following = self._cached
            if start <= utc and (end is None or utc < end):
                return mode, following

        self._cached = self._next(utc, self.minutes)
        return self._cached[2:]

    def _next(self, utc, minutes):
        def at(moment):
            local = moment.astimezone(self.zone)
            return minutes[local.weekday() * DAY + local.hour * 60 + local.minute]

        mode = at(utc)
        end = following = None
        if minutes.count(mode) != WEEK:
            cursor = utc.replace(second=0, microsecond=0)
            # A spring clock change can skip the only block of a week.
            for _ in range(2 * WEEK + DAY):
                cursor += timedelta(minutes=1)
                other = at(cursor)
                if other != mode:
                    end = cursor
                    following = {"at": cursor.astimezone(self.zone).isoformat(), "mode": other}
                    break
        return utc, end, mode, following

    def hold(self, mode, by, name, until, now):
        if mode not in MODES:
            raise PanelError("invalid", "Choose a valid mode.")
        ends_at_boundary = until is None
        if ends_at_boundary:
            _, boundary = self.scheduled(now)
            until = boundary and boundary["at"]
        else:
            try:
                end = datetime.fromisoformat(until)
                if end.utcoffset() is None:
                    # The panel's date picker enters wall time at the place, even when the phone is traveling.
                    end = end.replace(tzinfo=self.zone).astimezone(timezone.utc)
                if end <= now:
                    raise ValueError()
            except (ValueError, TypeError) as exc:
                raise PanelError("invalid", "Choose a future time at this place.") from exc
            until = end.astimezone(self.zone).isoformat()
        self._save(self.week, {"mode": mode, "by": by, "name": name, "until": until, "boundary": ends_at_boundary})

    def clear(self):
        self._save(self.week, None)

    def current(self, now):
        mode, following = self.scheduled(now)
        override = self.override
        if override and override["until"] and datetime.fromisoformat(override["until"]) <= now:
            self.clear()
            override = None
        if not override:
            return mode, "routine", None, following
        until = override["until"]
        next_change = None
        if until:
            local = datetime.fromisoformat(until).astimezone(self.zone)
            next_change = {"at": until, "mode": self.minutes[local.weekday() * DAY + local.hour * 60 + local.minute]}
        return override["mode"], override["by"], override["name"], next_change
