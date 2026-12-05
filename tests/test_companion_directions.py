import unittest
from unittest.mock import patch

from opticnerve.companion.directions import pan_range, past_stop, plan_turn, pocket_side, requested_direction, turn_side
from opticnerve.companion.remote import RemoteCamera
from opticnerve.companion.tools import SEEN_VIEW, CompanionTools
from opticnerve.errors import ConfigError

JPEG = b"\xff\xd8test\xff\xd9"
# The Pocket 3 over Wi-Fi (measured 2026-11-28): its blind sector runs from 225 to 312 (-48), around its left.
WIFI = (-48.0, 225.0)
# Over USB an aim reaches less, while the Pocket's own stick still turns the head out to the Wi-Fi stops.
USB = (-35.0, 215.0)


def direction(current, **args):
    return requested_direction(current, args) % 360


class DirectionTests(unittest.TestCase):
    def test_clock_hours_count_from_the_lens_the_speaker_or_the_body(self):
        # From the selfie side: the lens's 9 is the body's right, its 6 the body's front.
        self.assertEqual(direction(180, clock=9), 90)
        self.assertEqual(direction(180, clock=6), 0)
        self.assertEqual(direction(180, clock=12), 180)
        self.assertEqual(direction(0, clock=3), 90)
        # The speaker faces the lens: their right (3) is the lens's left, their 12 is behind the camera.
        self.assertEqual(direction(180, clock=3, whose="speaker"), 90)
        self.assertEqual(direction(0, clock=3, whose="speaker"), 270)
        self.assertEqual(direction(0, clock=12, whose="speaker"), 180)
        self.assertEqual(direction(0, clock=6, whose="speaker"), 0)
        # Facing a lens on its selfie side, the speaker stands behind the screen: their clock is the body's.
        for hour in range(1, 13):
            self.assertEqual(direction(180, clock=hour, whose="speaker"), direction(37, clock=hour, whose="pocket"))
        self.assertEqual(direction(90, clock=6, whose="pocket"), 180)

    def test_degrees_turn_from_the_lens_or_toward_the_speakers_side(self):
        self.assertEqual(requested_direction(10, {"degrees": -15}), -5)
        self.assertEqual(requested_direction(10, {"degrees": 30, "whose": "speaker"}), -20)
        self.assertEqual(requested_direction(10, {"degrees": 180, "whose": "pocket"}), 180)

    def test_odd_or_ambiguous_requests_are_refused_before_any_motion(self):
        for args in (
            {},
            {"clock": 3, "degrees": 90},
            {"degrees": 20000},
            {"degrees": float("nan")},
            {"degrees": True},
            {"clock": 0},
            {"clock": 13},
            {"clock": 3.5},
            {"clock": 3, "whose": "mine"},
            {"clock": 3, "speed": 1},
            # A whole turn from the lens or the speaker ends where it started: never "already there".
            {"degrees": 360},
            {"degrees": -360, "whose": "speaker"},
        ):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                requested_direction(0, args)
        self.assertEqual(requested_direction(0, {"degrees": 360, "whose": "pocket"}), 360)

    def test_a_reachable_direction_has_one_route_even_the_long_way_round(self):
        behind = plan_turn(0, 180, *WIFI)
        self.assertEqual((behind["pan_degrees"], behind["turn"], behind["long_way_round"]), (180, "right", False))
        # The body's 7 o'clock lies past the left stop: only turning right 210 degrees gets there.
        seven = plan_turn(0, -150, *WIFI)
        self.assertEqual((seven["pan_degrees"], seven["turn"], seven["travel_degrees"]), (210, "right", 210))
        self.assertTrue(seven["long_way_round"])
        back = plan_turn(180, 360, *WIFI)
        self.assertEqual((back["pan_degrees"], back["turn"]), (0, "left"))
        self.assertTrue(plan_turn(90.2, 90, *WIFI)["already_there"])
        # Within a degree past a stop it points at the stop.
        self.assertEqual(plan_turn(0, -48.6, *WIFI)["pan_degrees"], -48)

    def test_the_blind_sector_does_not_move_and_offers_both_stops(self):
        # The lens's 9 seen from the front: 42 degrees past the left stop, 45 past the right one.
        nine = plan_turn(0, -90, *WIFI)
        self.assertFalse(nine["reachable"])
        self.assertEqual(
            [(item["stop"], item["pan_degrees"], item["misses_by_degrees"], item["turn"]) for item in nine["options"]],
            [("left stop", -48, 42, "left"), ("right stop", 225, 45, "right")],
        )
        # A little more to the left at the left stop: staying misses by 15, the far side by 72 after a long turn.
        more = plan_turn(-48, -63, *WIFI)
        self.assertEqual(more["options"][0]["turn"], "none, already there")
        self.assertEqual((more["options"][1]["misses_by_degrees"], more["options"][1]["travel_degrees"]), (72, 273))
        # Looking right (90), behind the lens is 270: blind as well.
        self.assertFalse(plan_turn(90, 270, *WIFI)["reachable"])

    def test_only_a_turn_of_some_degrees_from_the_lens_or_the_speaker_has_a_side(self):
        self.assertEqual(turn_side(-40, {"degrees": -15}), "left")
        self.assertEqual(turn_side(-40, {"degrees": 30, "whose": "speaker"}), "left")
        self.assertEqual(turn_side(0, {"degrees": 179}), "right")
        for args in ({"degrees": 180}, {"degrees": -200}, {"degrees": 0}, {"degrees": -90, "whose": "pocket"}, {"clock": 9}):
            with self.subTest(args=args):
                self.assertIsNone(turn_side(0, args))

    def test_the_side_of_the_body_the_lens_faces(self):
        self.assertEqual(
            [pocket_side(pan) for pan in (0, 90, 179.9, 200, -90, -30)],
            ["front", "right", "selfie side", "selfie side", "left", "front"],
        )

    def test_past_a_stop_the_far_side_is_a_long_turn_away(self):
        left = past_stop("left", -48, *WIFI)
        self.assertEqual(left["blind_degrees_past_stop"], 87)
        # The far side is a camera_turn on the body's own directions: it keeps the tilt, whatever it is.
        self.assertEqual(
            left["far_side"], {"camera_turn": {"whose": "pocket", "degrees": 225}, "travel_degrees": 273, "turn": "right"}
        )
        self.assertEqual(past_stop("right", 225, *WIFI)["far_side"]["camera_turn"]["degrees"], -48)
        self.assertIsNone(past_stop("up", 0, *WIFI))

    def test_the_phone_must_report_a_pan_range_around_the_center(self):
        self.assertEqual(pan_range({"pan_range_degrees": [-35, 215]}), (-35, 215))
        for value in (None, [], [-48], [10, 225], [-48, "225"], [-48, float("inf")], (-48, 225)):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                pan_range({"pan_range_degrees": value})


class TurnToolTests(unittest.TestCase):
    def phone(self, pan=0.0, tilt=4.0, span=WIFI, during_status=None):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        state = {"pan": pan, "tilt": tilt, "calls": []}

        def call(command, arguments=None, timeout=8):
            state["calls"].append((command, arguments))
            if command == "status":
                if during_status is not None:
                    during_status()
                return {
                    "state_age_seconds": 0.05,
                    "pan_degrees": state["pan"],
                    "tilt_degrees": state["tilt"],
                    "pan_range_degrees": list(span),
                }
            if command == "aim":
                state["pan"] = arguments["pan_degrees"]
                if arguments["tilt_degrees"] is not None:
                    state["tilt"] = arguments["tilt_degrees"]
                return {"stopped": True, "limit_reached": False, "pan_degrees": state["pan"], "tilt_degrees": state["tilt"]}
            if command == "move":
                state["tilt"] += 1.4 if arguments["direction"] == "up" else -1.4
                return {"stopped": True, "limit_reached": False, "pan_degrees": state["pan"], "tilt_degrees": state["tilt"]}
            raise AssertionError(command)

        return camera, state, patch.object(camera, "_call", side_effect=call)

    def test_turning_to_the_lens_6_from_the_selfie_side_turns_the_pan_alone(self):
        # Past the tilt an aim may ask for (the stick tilts up to 110 over Wi-Fi): the turn leaves it as it is.
        camera, state, calls = self.phone(pan=180.1, tilt=104.0)
        with calls:
            outcome = CompanionTools(camera, "Mochi").run("camera_turn", {"clock": 6}, vision="on-demand", look=lambda: JPEG)
        self.assertEqual(state["calls"][-1], ("aim", {"pan_degrees": 0.1, "tilt_degrees": None}))
        self.assertEqual(outcome.result["tilt_degrees"], 104.0)
        self.assertTrue(outcome.result["moved"])
        self.assertEqual((outcome.result["turned"]["turn"], outcome.result["pocket_side"]), ("left", "front"))
        self.assertEqual(outcome.image, JPEG)

    def test_a_blind_direction_stays_put_and_offers_the_stops(self):
        camera, state, calls = self.phone(pan=0.0)
        tools = CompanionTools(camera, "Mochi")
        tools._view = "a view to select from"
        with calls:
            outcome = tools.run("camera_turn", {"clock": 9}, vision="on-demand", look=lambda: JPEG)
        self.assertNotIn("aim", [command for command, _ in state["calls"]])
        self.assertFalse(outcome.result["moved"])
        # Staying put keeps a selection view, and the result still shows the view it stays at.
        self.assertEqual(tools._view, "a view to select from")
        self.assertEqual((outcome.image, outcome.result["new_view"]), (JPEG, SEEN_VIEW))
        self.assertEqual([item["pan_degrees"] for item in outcome.result["options"]], [-48, 225])
        self.assertIn("ask", outcome.result["next"])

    def test_a_bit_more_to_one_side_past_the_stop_goes_to_the_stop_and_tells_what_lies_beyond(self):
        camera, state, calls = self.phone(pan=-40.0)
        with calls:
            outcome = CompanionTools(camera, "Mochi").run("camera_turn", {"degrees": -15}, vision="on-demand", look=lambda: JPEG)
        self.assertEqual(state["calls"][-1], ("aim", {"pan_degrees": -48.0, "tilt_degrees": None}))
        result = outcome.result
        self.assertTrue(result["moved"] and result["limit_reached"])
        self.assertEqual(result["short_by_degrees"], 7)
        # Looking past the left stop from the right one would miss that direction by even more.
        self.assertEqual(result["past_stop"]["far_side"]["camera_turn"]["degrees"], 225)
        self.assertEqual(result["past_stop"]["far_side"]["misses_by_degrees"], 80)
        self.assertEqual(outcome.image, JPEG)

    def test_a_bit_more_at_the_stop_stays_and_turning_round_into_the_blind_sector_asks(self):
        camera, state, calls = self.phone(pan=-48.1)
        with calls:
            outcome = CompanionTools(camera, "Mochi").run("camera_turn", {"degrees": -15})
        self.assertFalse(outcome.result["moved"])
        self.assertTrue(outcome.result["limit_reached"])
        self.assertNotIn("aim", [command for command, _ in state["calls"]])
        camera, state, calls = self.phone(pan=90.0)
        with calls:
            outcome = CompanionTools(camera, "Mochi").run("camera_turn", {"degrees": 180})
        self.assertFalse(outcome.result["moved"])
        self.assertIn("options", outcome.result)
        self.assertNotIn("aim", [command for command, _ in state["calls"]])

    def test_a_side_turn_from_past_a_stop_never_sweeps_the_other_way(self):
        def turn(pan, degrees):
            camera, state, calls = self.phone(pan=pan, span=USB)
            with calls:
                outcome = CompanionTools(camera, "Mochi").run("camera_turn", {"degrees": degrees})
            aims = [arguments["pan_degrees"] for command, arguments in state["calls"] if command == "aim"]
            return aims, outcome.result

        # The stick left the head at -42, past the USB aim's left stop at -35.
        aims, result = turn(-42.0, 5)
        self.assertEqual(aims, [-35.0])
        self.assertEqual((result["turned"]["turn"], result["turned"]["travel_degrees"]), ("right", 7.0))
        self.assertFalse(result["limit_reached"])
        aims, result = turn(-42.0, -15)
        self.assertEqual(aims, [])
        self.assertTrue(result["limit_reached"])
        self.assertEqual((result["short_by_degrees"], result["past_stop"]["far_side"]["travel_degrees"]), (15, 257))
        aims, result = turn(220.0, -2)
        self.assertEqual((aims, result["turned"]["turn"]), ([215.0], "left"))
        aims, result = turn(220.0, 10)
        self.assertEqual((aims, result["past_stop"]["stop"]), ([], "right stop"))
        aims, result = turn(200.0, 30)
        self.assertEqual((aims, result["short_by_degrees"]), ([215.0], 15))

    def test_nulls_count_as_absent_and_odd_arguments_fail_before_the_camera_is_asked(self):
        camera, state, calls = self.phone(pan=0.0)
        tools = CompanionTools(camera, "Mochi")
        with calls:
            outcome = tools.run(
                "camera_turn",
                {"clock": 3, "degrees": None, "whose": None, "look_after": None},
                vision="on-demand",
                look=lambda: JPEG,
            )
            self.assertEqual((outcome.result["pan_degrees"], outcome.image), (90.0, JPEG))
            state["calls"].clear()
            for args in ({"clock": 3, "invented": None}, {"degrees": 20000}, {"degrees": 360}, {}):
                with self.subTest(args=args), self.assertRaises(ConfigError):
                    tools.run("camera_turn", args)
            tools._view = "a view to select from"
            with self.assertRaises(ConfigError):
                tools.run("camera_move", {"direction": "up", "speed": "fast"})
            with self.assertRaises(ConfigError):
                tools.run("camera_aim", {"pan_degrees": "left", "tilt_degrees": 0})
        self.assertEqual(state["calls"], [])
        self.assertEqual(tools._view, "a view to select from")

    def test_a_stop_while_the_phone_answers_ends_a_turn_that_would_not_move(self):
        holder = {}
        camera, state, calls = self.phone(pan=0.0, during_status=lambda: holder["tools"].admit("camera_stop"))
        tools = holder["tools"] = CompanionTools(camera, "Mochi")
        queued = tools.admit("camera_turn", {"clock": 9})

        def look():
            raise AssertionError("a canceled turn must not look")

        with calls, self.assertRaisesRegex(ConfigError, "stop canceled"):
            tools.run("camera_turn", {"clock": 9}, vision="on-demand", look=look, cancellation=queued)
        self.assertEqual([command for command, _ in state["calls"]], ["status"])

    def test_already_pointing_there_does_not_move_but_shows_the_view(self):
        camera, state, calls = self.phone(pan=90.0)
        with calls:
            # A realtime model may send the parameters it leaves out as null.
            outcome = CompanionTools(camera, "Mochi").run(
                "camera_turn", {"clock": 3, "degrees": None, "whose": "pocket"}, vision="on-demand", look=lambda: JPEG
            )
        self.assertTrue(outcome.result["already_there"])
        self.assertEqual(outcome.image, JPEG)
        self.assertNotIn("aim", [command for command, _ in state["calls"]])

    def test_a_stop_cancels_a_queued_turn_before_it_reads_the_camera(self):
        camera, state, calls = self.phone(pan=0.0)
        tools = CompanionTools(camera, "Mochi")
        queued = tools.admit("camera_turn", {"clock": 3})
        tools.admit("camera_stop")
        with calls, self.assertRaisesRegex(ConfigError, "stop canceled"):
            tools.run("camera_turn", {"clock": 3}, cancellation=queued)
        self.assertEqual(state["calls"], [])
        with calls:
            self.assertTrue(tools.run("camera_turn", {"clock": 3}).result["moved"])

    def test_a_camera_that_turns_pans_only_with_camera_turn_and_tilts_with_camera_move(self):
        # Two tools that both pan let a voice model take tiny stick steps for "a bit more to the left".
        camera, state, calls = self.phone(pan=-40.0)
        tools = CompanionTools(camera, "Mochi")
        move = {tool.name: tool for tool in tools.catalog([])}["camera_move"]
        self.assertEqual(move.parameters["properties"]["direction"]["enum"], ["up", "down"])
        with calls:
            with self.assertRaisesRegex(ConfigError, "camera_turn"):
                tools.run("camera_move", {"direction": "left"})
            self.assertEqual(state["calls"], [])
            self.assertEqual(tools.run("camera_move", {"direction": "up"}).result["tilt_degrees"], 5.4)

    def test_only_a_camera_that_aims_offers_the_turn_and_its_guidance(self):
        camera, _, _ = self.phone()
        tools = CompanionTools(camera, "Mochi")
        catalog = {tool.name: tool for tool in tools.catalog([])}
        self.assertEqual(catalog["camera_turn"].parameters["properties"]["whose"]["enum"], ["camera", "speaker", "pocket"])
        self.assertNotIn("Back to the start", catalog["camera_aim"].description)
        self.assertIn("camera_turn", tools.instructions("on-demand"))

        class NoAngles:
            can_record = can_settings = can_track = routes_voice = can_aim = False

        stick_only = CompanionTools(NoAngles(), "Mochi")
        self.assertNotIn("camera_turn", {tool.name for tool in stick_only.catalog([])})
        stick_move = {tool.name: tool for tool in stick_only.catalog([])}["camera_move"]
        self.assertEqual(stick_move.parameters["properties"]["direction"]["enum"], ["left", "right", "up", "down"])
        self.assertNotIn("camera_turn", stick_only.instructions("on-demand"))
        with self.assertRaisesRegex(ConfigError, "absolute direction"):
            stick_only.run("camera_turn", {"clock": 6})


if __name__ == "__main__":
    unittest.main()
