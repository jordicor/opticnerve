from __future__ import annotations

import unittest

import numpy as np

from opticnerve.mind.camera_model import C210, POCKET3, Pose
from opticnerve.mind.orientation import locate
from tests.scenes import view


class OrientationTests(unittest.TestCase):
    def reference(self, pose, model=C210):
        return {
            "file": "test.jpg",
            "yaw": pose.yaw,
            "pitch": pose.pitch,
            "persons": [],
            "things": [],
            "reached": model.head_position(pose.yaw, pose.pitch),
            "approach": 0,
        }

    def test_a_turned_head_is_recognized_and_a_changed_base_is_flagged(self):
        for model in (C210, POCKET3):
            reference_pose = Pose(25, 12)
            reference = view(reference_pose, model=model)
            current_pose = Pose(37, 8)
            current = view(current_pose, model=model)
            stops = [self.reference(reference_pose, model)]
            result = locate(current, model.head_position(37, 8), model, stops, lambda s: reference)
            self.assertEqual(result["status"], "matched", result)
            self.assertAlmostEqual(result["yaw"], 37, delta=0.5)
            self.assertAlmostEqual(result["pitch"], 8, delta=0.5)
            result = locate(current, model.head_position(5, 8), model, stops, lambda s: reference)
            self.assertEqual(result["status"], "misaligned", result)
            self.assertGreater(result["orientation_error_deg"], 25)

    def test_blank_unrelated_and_people_only_references_are_unknown(self):
        pose = Pose(20, 12)
        reference = view(pose)
        stop = self.reference(pose)
        blank = np.full_like(reference, 120)
        unrelated = np.random.default_rng(0).integers(0, 256, reference.shape, dtype=np.uint8)
        for current in (blank, unrelated):
            self.assertEqual(locate(current, (0, 0), C210, [stop], lambda s: reference)["status"], "unknown")
        stop["persons"] = [{"box": [0, 0, 1, 1]}]
        self.assertEqual(locate(reference, (0, 0), C210, [stop], lambda s: reference)["status"], "unknown")

    def test_a_saved_pose_refinement_is_not_mistaken_for_a_moved_camera(self):
        pose = Pose(25, 12)
        reference = view(pose)
        stop = self.reference(pose)
        stop["yaw"] += 6
        stop["pitch"] += 6
        result = locate(reference, C210.head_position(25, 12), C210, [stop], lambda s: reference)
        self.assertEqual(result["status"], "matched", result)
        self.assertLess(result["orientation_error_deg"], 0.1)
