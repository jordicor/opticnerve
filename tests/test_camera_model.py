from __future__ import annotations

import unittest

import numpy as np

from opticnerve.errors import ConfigError
from opticnerve.mind.camera_model import (
    C210,
    CameraModel,
    Frame,
    Pose,
    approaches,
    box_directions,
    directions,
    refine_poses,
    rotation,
)
from tests.scenes import box_around, view

# A 2x2 block of scan stops: overlapping views up, down, left and right.
STOPS = [(-0.1, 0.0), (0.2, 0.0), (0.2, -0.45), (-0.1, -0.45)]
# Where each frame really looks, off the model's prediction: the head's errors average out (the model was fit
# to them), so the pull back to the model sets where the frames look as a whole.
TRUE_NUDGES = [(0.3, -0.2), (1.0, -0.6), (-0.9, 0.5), (-0.4, 0.3)]


def scan_frames(nudged=True):
    ways = approaches(STOPS)
    frames = []
    for (pan, tilt), way, nudge in zip(STOPS, ways, TRUE_NUDGES):
        yaw, pitch = C210.head_angles(pan, tilt, way)
        dy, dp = nudge if nudged else (0.0, 0.0)
        frames.append(Frame(pan, tilt, way, view(Pose(yaw + dy, pitch + dp))))
    return frames


class LensTests(unittest.TestCase):
    def test_project_inverts_rays_over_the_whole_frame(self):
        xs, ys = np.meshgrid(np.linspace(0, 1919, 9), np.linspace(0, 1079, 7))
        points = np.stack([xs.ravel(), ys.ravel()], 1)
        back = C210.project(C210.rays(points, 1920, 1080), 1920, 1080)
        self.assertLess(float(np.abs(back - points).max()), 0.05)

    def test_the_model_does_not_depend_on_the_resolution(self):
        points = np.array([[100.0, 50.0], [1800.0, 1000.0], [960.0, 540.0]])
        np.testing.assert_allclose(C210.rays(points / 3, 640, 360), C210.rays(points, 1920, 1080), atol=1e-6)

    def test_the_principal_point_looks_straight_ahead_and_behind_is_nowhere(self):
        k = C210.k(1920, 1080)
        np.testing.assert_allclose(C210.rays([[k[0, 2], k[1, 2]]], 1920, 1080), [[0.0, 0.0, 1.0]], atol=1e-9)
        self.assertTrue(np.isnan(C210.project(np.array([[0.0, 0.0, -1.0]]), 1920, 1080)).all())

    def test_the_lens_sees_about_84_degrees_from_edge_to_edge(self):
        k = C210.k(1920, 1080)
        edges = directions(C210.rays([[0.0, k[1, 2]], [1919.0, k[1, 2]]], 1920, 1080))
        self.assertAlmostEqual(float(edges[0, 0] - edges[1, 0]), 84.0, delta=1.5)
        self.assertGreater(edges[0, 0], edges[1, 0], "yaw grows to the left")


class HeadTests(unittest.TestCase):
    def test_head_position_inverts_head_angles(self):
        for pan in (-1.0, -0.3, 0.6):
            for tilt in (-1.0, 0.0, 0.5):
                yaw, pitch = C210.head_angles(pan, tilt)
                np.testing.assert_allclose(C210.head_position(yaw, pitch), (pan, tilt), atol=1e-12)
        self.assertAlmostEqual(C210.head_position(190.0, 0.0)[0], C210.head_position(-170.0, 0.0)[0])

    def test_the_way_the_pan_arrives_moves_the_view_by_the_backlash(self):
        rising, _ = C210.head_angles(0.5, 0.0, 1)
        falling, _ = C210.head_angles(0.5, 0.0, -1)
        unknown, _ = C210.head_angles(0.5, 0.0, 0)
        self.assertAlmostEqual(rising - falling, C210.backlash)
        self.assertAlmostEqual(unknown, (rising + falling) / 2)

    def test_approaches_follow_the_last_pan_move(self):
        self.assertEqual(approaches(STOPS), [0, 1, 1, -1])
        self.assertEqual(approaches(STOPS, start_pan=0.5), [-1, 1, 1, -1])
        self.assertEqual(approaches([(0.2, 0.0), (0.2, -0.45)], start_pan=0.2), [0, 0])

    def test_yaw_turns_left_and_pitch_looks_up(self):
        forward = np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(rotation(90.0, 0.0) @ forward, [-1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(directions(np.array([rotation(30.0, 20.0) @ forward])), [[30.0, 20.0]], atol=1e-9)

    def test_the_model_round_trips_through_a_dict_and_a_broken_one_fails_with_a_fix(self):
        self.assertEqual(CameraModel.from_dict(C210.to_dict()), C210)
        with self.assertRaisesRegex(ConfigError, "scan again"):
            CameraModel.from_dict({"f_norm": "wide"})


class BoxTests(unittest.TestCase):
    def test_a_box_points_at_its_thing(self):
        pose = Pose(30.0, -10.0)
        center, corners = box_directions(C210, pose, box_around(pose, 18.0, -4.0, (5.0, 3.0), 1920, 1080), 1920, 1080)
        np.testing.assert_allclose(center, [18.0, -4.0], atol=0.3)
        # The box is the upright bounding box of the thing's distorted outline: it covers it, and a bit more.
        for axis, size in ((0, 10.0), (1, 6.0)):
            span = float(corners[:, axis].max() - corners[:, axis].min())
            self.assertGreater(span, size - 0.2)
            self.assertLess(span, size + 1.0)


class RefineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = scan_frames()

    def test_the_overlaps_bring_every_frame_back_to_where_it_looked(self):
        frames = [Frame(f.pan, f.tilt, f.approach, f.image) for f in self.frames]
        report = refine_poses(frames, C210)
        self.assertEqual((report["pairs"], report["refined"]), (6, 4))
        self.assertGreater(report["median_px_before"], 5.0)
        self.assertLess(report["median_px_after"], 0.5)
        for frame, truth in zip(frames, TRUE_NUDGES):
            np.testing.assert_allclose(frame.nudge, truth, atol=0.1)
            yaw, pitch = C210.head_angles(frame.pan, frame.tilt, frame.approach)
            np.testing.assert_allclose((frame.pose.yaw, frame.pose.pitch), (yaw + truth[0], pitch + truth[1]), atol=0.1)

    def test_only_the_free_frame_moves(self):
        frames = [Frame(f.pan, f.tilt, f.approach, f.image, nudge=n) for f, n in zip(self.frames, TRUE_NUDGES)]
        frames[2].nudge = (0.0, 0.0)
        report = refine_poses(frames, C210, free=[2])
        self.assertEqual(report["refined"], 1)
        for index, (frame, truth) in enumerate(zip(frames, TRUE_NUDGES)):
            if index != 2:
                np.testing.assert_allclose(frame.nudge, truth, atol=1e-9, err_msg="a fixed frame keeps its stored nudge")
        np.testing.assert_allclose(frames[2].nudge, TRUE_NUDGES[2], atol=0.1)

    def test_a_frame_far_from_where_the_model_says_is_not_matched(self):
        # The second frame really looks 16 degrees off (a false match on a bare wall says the same): the head is
        # never that far off, so its matches are dropped and it keeps the model's pose.
        frames = [Frame(f.pan, f.tilt, f.approach, f.image) for f in self.frames[:1]]
        yaw, pitch = C210.head_angles(*STOPS[1], approaches(STOPS)[1])
        frames.append(Frame(*STOPS[1], approaches(STOPS)[1], view(Pose(yaw + 16.0, pitch))))
        report = refine_poses(frames, C210)
        self.assertEqual((report["pairs"], report["refined"]), (0, 0))
        self.assertEqual(frames[1].nudge, (0.0, 0.0))

    def test_blank_frames_keep_the_model(self):
        blank = np.full((360, 640, 3), 120, np.uint8)
        frames = [Frame(pan, tilt, 0, blank) for pan, tilt in STOPS[:2]]
        report = refine_poses(frames, C210)
        self.assertEqual((report["pairs"], report["refined"], report["median_px_after"]), (0, 0, None))
        self.assertEqual(frames[1].pose, Pose(*C210.head_angles(0.2, 0.0)))


if __name__ == "__main__":
    unittest.main()
