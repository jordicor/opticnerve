"""Gaze simulations: delayed observations in world coordinates, without a camera or a clock wait."""

import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

from opticnerve.live import GazeKeeper
from opticnerve.mind.camera_model import C200, C210, Pose
from opticnerve.pet.faces import Face, FaceWatch, Sighting
from opticnerve.realtime import VisionState


class Head:
    def __init__(self):
        self.position = (0.0, 0.0)
        self.turns = []
        self.since = 10.0

    def still_position(self):
        return self.position

    def seconds_since_motion(self):
        return self.since

    def look_at(self, pan, tilt, speed):
        self.position = (pan, tilt)
        self.turns.append(self.position)


@unittest.skipIf(cv2 is None, "The vision extra is not installed")
class PredictiveGazeTests(unittest.TestCase):
    def setup_gaze(self, model=C210):
        self.now = 100.0
        self.model = model
        self.body = Head()
        self.watch = FaceWatch(clock=lambda: self.now)
        self.vision = VisionState("on-demand")
        self.gaze = GazeKeeper(self.body, self.watch, [].append, model=model, clock=lambda: self.now, vision=self.vision)
        self.gaze.begin()

    def observe(self, positions=(), *, head_known=True, at=None):
        head = self.body.position
        faces = []
        for position in positions:
            ray = np.array([0.0, 0.0, 1.0]) @ Pose(*self.model.head_angles(*position)).rotation().T
            x, y = self.model.project(ray.reshape(1, 3) @ Pose(*self.model.head_angles(*head)).rotation(), 640, 360)[0]
            faces.append(Face(x=x / 640 - 0.05, y=y / 360 - 0.05, width=0.1, height=0.1, score=0.95, yaw_ratio=0.0))
        self.watch.publish(Sighting(self.now if at is None else at, tuple(faces), head if head_known else None))
        self.gaze._step()

    def moving_partner(self):
        self.observe([(0.0, 0.0)])
        self.now += 0.5
        self.observe([(0.04, 0.0)])

    def test_leads_the_stream_delay_in_world_coordinates_on_both_models(self):
        for model in (C210, C200):
            with self.subTest(model=model.pan_deg):
                self.setup_gaze(model)
                self.moving_partner()
                self.assertGreater(self.body.position[0], 0.12, "the target leads the last delayed observation")
                self.now += 0.5
                self.observe([(0.08, 0.0)])
                self.assertGreater(self.body.position[0], 0.15)
                # Moving the camera must not turn a stationary person into a fast target.
                self.now += 0.5
                self.observe([(0.08, 0.0)])
                self.assertAlmostEqual(self.body.position[0], 0.08, delta=0.012)

    def test_profile_loss_coasts_briefly_without_switching_to_a_passerby(self):
        self.setup_gaze()
        self.observe([(0.0, 0.0)])
        self.now += 0.5
        self.observe([(0.010, 0.0)])
        initial = self.body.position[0]
        self.assertEqual(self.body.turns, [], "the first prediction stays inside the dead zone")
        self.now += 1.5
        self.observe([(-0.25, 0.0)])
        self.assertGreater(self.body.position[0], initial)
        self.assertGreater(self.body.position[0], 0.0)
        count = len(self.body.turns)
        for _ in range(5):
            self.now += 0.5
            self.observe()
        self.assertEqual(len(self.body.turns), count, "prediction ends two seconds after the last real match")

    def test_a_face_leaving_the_edge_keeps_its_direction_of_travel(self):
        self.setup_gaze()
        # Incoming images still refer to the previous head pose; here the head starts left of the person.
        self.body.position = (0.12, 0.0)
        self.observe([(0.0, 0.0)])
        self.now += 0.5
        self.observe([(-0.05, 0.0)])
        self.assertLess(self.body.position[0], -0.12)
        self.now += 0.5
        self.observe()
        self.assertLess(self.body.position[0], -0.12)

    def test_direction_reversal_uses_the_new_motion(self):
        self.setup_gaze()
        self.moving_partner()
        self.now += 0.5
        self.observe([(0.01, 0.0)])
        self.assertLess(self.body.position[0], 0.0)

    def test_unknown_head_or_stalled_video_cannot_drive_a_prediction(self):
        self.setup_gaze()
        self.moving_partner()
        count = len(self.body.turns)
        self.now += 0.5
        self.observe(head_known=False)
        self.now += 0.5
        self.observe([(0.3, 0.0)], head_known=False)
        self.now += 2.0
        self.gaze._step()
        self.assertEqual(len(self.body.turns), count)

    def test_the_last_still_frame_cannot_undo_a_gesture_during_settling(self):
        self.setup_gaze()
        self.observe([(0.0, 0.0)])
        self.body.position = (0.12, 0.0)
        self.body.since = 0.1
        self.now += 0.45
        self.gaze._step()
        self.assertEqual(self.body.turns, [])
        self.body.since = 3.0
        self.now += 3.0
        self.observe([(0.0, 0.0)])
        self.assertAlmostEqual(self.body.position[0], 0.0, delta=0.012)

    def test_vision_disabled_while_reading_head_position_prevents_the_turn(self):
        self.setup_gaze()

        def position():
            self.vision.set_enabled(False)
            return self.body.position

        self.body.still_position = position
        self.observe([(0.2, 0.0)])
        self.assertEqual(self.body.turns, [])

    def test_old_or_duplicate_frames_do_not_create_velocity(self):
        self.setup_gaze()
        self.observe([(0.1, 0.0)])
        count = len(self.body.turns)
        self.now += 0.2
        self.gaze._step()
        self.observe([(-0.3, 0.0)], at=99.9)
        self.gaze._step()
        self.assertEqual(len(self.body.turns), count)

    def test_prediction_stops_at_both_physical_limits_without_wrapping(self):
        for model in (C210, C200):
            for sign in (-1, 1):
                with self.subTest(model=model.pan_deg, sign=sign):
                    self.setup_gaze(model)
                    self.body.position = (sign * 0.9, sign * 0.7)
                    self.observe([(sign * 0.9, sign * 0.7)])
                    self.now += 0.5
                    self.observe([(sign * 0.95, sign * 0.8)])
                    pan, tilt = self.body.position
                    self.assertAlmostEqual(pan, sign)
                    self.assertTrue(-1 <= tilt <= 1)

    def test_stay_and_vision_off_cancel_predictive_motion(self):
        self.setup_gaze()
        self.moving_partner()
        self.gaze.on_tool("look_at", {"stay": True})
        count = len(self.body.turns)
        self.now += 0.5
        self.observe([(0.08, 0.0)])
        self.assertEqual(len(self.body.turns), count)
        self.vision.set_enabled(False)
        self.gaze._step()
        self.vision.set_enabled(True)
        self.gaze._step()
        self.gaze.on_tool("find_person", {})
        self.now += 0.5
        self.observe()
        self.assertEqual(len(self.body.turns), count)

    def test_reacquisition_after_loss_starts_with_no_old_velocity(self):
        self.setup_gaze()
        self.moving_partner()
        self.now += 5.0
        self.observe([(-0.1, 0.0)])
        self.assertAlmostEqual(self.body.position[0], -0.1, delta=0.012)

    def test_reacquisition_prefers_the_old_partner_even_after_a_long_gap(self):
        self.setup_gaze()
        self.moving_partner()
        self.now += 5.0
        self.observe([(0.35, 0.0), (0.04, 0.0)])
        self.assertAlmostEqual(self.body.position[0], 0.04, delta=0.012)

    def test_association_covers_travel_while_the_motor_and_stream_settle(self):
        for continued in (True, False):
            with self.subTest(continued=continued):
                self.setup_gaze()
                self.observe([(0.0, 0.0)])
                self.now += 0.5
                self.observe([(0.056, 0.0)])
                self.now += 2.6
                self.observe([(0.347 if continued else 0.056, 0.0)])
                if continued:
                    self.assertGreater(self.body.position[0], 0.4)
                else:
                    self.assertAlmostEqual(self.body.position[0], 0.056, delta=0.012)
