import unittest
from datetime import datetime

from opticnerve.config import Config
from opticnerve.panel.control import PanelError
from opticnerve.routine import Routine

from .helpers import temp_home


class RoutineTests(unittest.TestCase):
    def test_week_wrap_manual_and_away_expiration_survive_restart(self):
        with temp_home({"OPTICNERVE_TIMEZONE": "America/New_York"}):
            config = Config.load("")
            schedule = Routine(config)
            week = {"default": "companion", "blocks": [{"days": [6], "start": "22:00", "end": "08:00", "mode": "quiet"}]}
            schedule.replace(week)
            now = datetime.fromisoformat("2026-12-06T23:00:00-05:00")
            schedule.hold("privacy", "person", "Ana", None, now)
            schedule = Routine(config)
            self.assertEqual(
                schedule.current(now), ("privacy", "person", "Ana", {"at": "2026-12-07T08:00:00-05:00", "mode": "companion"})
            )
            morning = datetime.fromisoformat("2026-12-07T08:00:00-05:00")
            self.assertEqual(schedule.current(morning)[:2], ("companion", "routine"))
            schedule.hold("guardian", "away", None, "2026-12-14T12:00:00-05:00", morning)
            self.assertEqual(Routine(config).current(morning)[:2], ("guardian", "away"))
            self.assertEqual(schedule.current(datetime.fromisoformat("2026-12-14T12:00:00-05:00"))[:2], ("companion", "routine"))
            with self.assertRaises(PanelError):
                schedule.replace(
                    {**week, "blocks": week["blocks"] + [{"days": [0], "start": "07:59", "end": "09:00", "mode": "guardian"}]}
                )
            self.assertEqual(Routine(config).week, week)

    def test_new_week_preserves_timed_mode_and_updates_a_boundary_hold(self):
        with temp_home({"OPTICNERVE_TIMEZONE": "America/New_York"}):
            schedule = Routine(Config.load(""))
            now = datetime.fromisoformat("2026-03-02T09:00:00-05:00")
            schedule.now = lambda: now
            week = {"default": "companion", "blocks": [{"days": [6], "start": "02:00", "end": "02:30", "mode": "quiet"}]}
            schedule.hold("guardian", "person", "Ana", None, now)
            schedule.replace(week)
            self.assertEqual(schedule.current(now)[3], {"at": "2026-03-15T02:00:00-04:00", "mode": "quiet"})
            until = "2026-03-16T09:00:00-04:00"
            schedule.hold("privacy", "person", "Ana", until, now)
            schedule.replace({"default": "guardian", "blocks": []})
            self.assertEqual(schedule.current(now), ("privacy", "person", "Ana", {"at": until, "mode": "guardian"}))

    def test_spring_jump_skips_missing_local_minutes_and_repeated_hour_uses_local_week(self):
        with temp_home({"OPTICNERVE_TIMEZONE": "America/New_York", "OPTICNERVE_QUIET_HOURS": "02:30-04:00"}):
            schedule = Routine(Config.load(""))
            now = datetime.fromisoformat("2026-03-08T01:58:00-05:00")
            self.assertEqual(schedule.current(now)[3], {"at": "2026-03-08T03:00:00-04:00", "mode": "quiet"})
            schedule.replace(
                {"default": "quiet", "blocks": [{"days": [6], "start": "01:30", "end": "02:00", "mode": "guardian"}]}
            )
            now = datetime.fromisoformat("2026-11-01T01:55:00-04:00")
            self.assertEqual(schedule.current(now)[3], {"at": "2026-11-01T01:00:00-05:00", "mode": "quiet"})
