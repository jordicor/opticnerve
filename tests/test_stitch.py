from __future__ import annotations

import unittest

import numpy as np

from opticnerve.mind.camera_model import C210, Pose
from opticnerve.mind.stitch import BACKGROUND, Canvas, canvas_for, draw_places, frame_window, render, warp
from tests.scenes import view, world_color

# Three frames at eye level: two that overlap, and one across the back (yaw +-180), where the canvas wraps.
POSES = [Pose(0.0, 16.0), Pose(50.0, 16.0), Pose(175.0, 16.0)]


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image, cls.canvas = render(C210, [(view(pose), pose) for pose in POSES])

    def difference(self, yaw: float, pitch: float) -> float:
        x, y = self.canvas.point(yaw, pitch)
        return float(np.abs(self.image[y, x].astype(int) - world_color(yaw, pitch).astype(int)).mean())

    def test_every_frame_lands_where_it_looks(self):
        rng = np.random.default_rng(1)
        differences = []
        for _ in range(300):
            pose = POSES[int(rng.integers(0, len(POSES)))]
            differences.append(self.difference(pose.yaw + rng.uniform(-30, 30), pose.pitch + rng.uniform(-15, 15)))
        self.assertLess(float(np.median(differences)), 5.0)
        self.assertLess(float(np.percentile(differences, 90)), 12.0)

    def test_a_frame_across_the_back_shows_at_both_ends(self):
        width = self.canvas.size[0]
        left, _ = self.canvas.point(178.0, 16.0)
        right, _ = self.canvas.point(-170.0, 16.0)
        self.assertLess(left, width * 0.05)
        self.assertGreater(right, width * 0.95)
        near = [self.difference(yaw, pitch) for yaw in (176.0, 179.0, -178.0, -172.0, -165.0) for pitch in (10.0, 16.0, 22.0)]
        self.assertLess(float(np.median(near)), 5.0)

    def test_nothing_seen_is_background_and_the_picture_keeps_only_the_rows_seen(self):
        x, y = self.canvas.point(-90.0, 16.0)
        self.assertEqual(self.image[y, x].tolist(), [BACKGROUND] * 3)
        self.assertAlmostEqual(self.canvas.px_per_deg, 8.0, delta=0.1, msg="as much detail as 640-wide frames hold")
        density = self.canvas.px_per_deg
        self.assertEqual(self.image.shape[:2], (round(self.canvas.pitch_span * density), round(360 * density)))
        self.assertLess(self.canvas.pitch_top, 16.0 + 30.0, "the top is where the frames end, not the ceiling")
        self.assertGreater(self.canvas.pitch_top - self.canvas.pitch_span, 16.0 - 30.0)

    def test_places_are_drawn_where_they_are(self):
        places = [
            {"name": "sofa", "yaw_range": [-5.0, 5.0], "pitch_range": [10.0, 20.0], "interest": 3},
            {"name": "shelf", "yaw_range": [45.0, 55.0], "pitch_range": [10.0, 20.0], "interest": 1},
        ]
        before = self.image.copy()
        drawn = draw_places(self.image, self.canvas, places)
        x, y = self.canvas.point(5.0, 15.0)  # the sofa's right edge
        self.assertEqual(drawn[y, x].tolist(), [0, 255, 255])
        x, y = self.canvas.point(45.0, 15.0)
        self.assertEqual(drawn[y, x].tolist(), [210, 210, 210])
        self.assertTrue(np.array_equal(self.image, before), "the panorama itself is not drawn on")


class CanvasTests(unittest.TestCase):
    def test_poles_inside_a_frame_are_kept_and_cover_every_longitude(self):
        from opticnerve.mind.camera_model import POCKET3

        blank = np.full((180, 320, 3), 120, np.uint8)
        for pitch in (90, -90, 80, -80):
            pose = Pose(17, pitch)
            left, right, top, bottom = frame_window(POCKET3, pose, 320, 180)
            self.assertEqual(left - right, 360)
            self.assertEqual(top if pitch > 0 else bottom, 90 if pitch > 0 else -90)
            canvas = canvas_for(POCKET3, [(blank, pose)], 2)
            self.assertLessEqual(canvas.pitch_top, 90)
            self.assertGreaterEqual(canvas.pitch_top - canvas.pitch_span, -90)
            projected = warp(POCKET3, blank, pose, canvas)
            polar_row = projected.weight[0 if pitch > 0 else -1]
            self.assertGreater(float((polar_row > 0).mean()), 0.98)

    def test_yaw_180_is_the_left_edge_and_the_picture_reads_left_to_right(self):
        canvas = Canvas(16.0, 40.0, 60.0)
        self.assertEqual(canvas.size, (5760, 960))
        self.assertEqual(canvas.point(180.0, 40.0), (0, 0))
        self.assertEqual(canvas.point(0.0, 10.0), (2880, 480))
        self.assertEqual(canvas.point(-90.0, 40.0)[0], 4320)
        self.assertEqual(canvas.at(4.0).size, (1440, 240))


if __name__ == "__main__":
    unittest.main()
