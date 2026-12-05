import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from opticnerve.companion.image_analysis import PreviewAnalysis, measure
from opticnerve.companion.tools import CompanionTools
from opticnerve.errors import ConfigError


class ImageAnalysisTests(unittest.TestCase):
    def test_small_highlights_survive_without_thumbnail_averaging(self):
        pixels = np.zeros((720, 1280, 3), dtype=np.uint8)
        pixels[:, 1::2] = 255
        jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes()
        result, _ = PreviewAnalysis().run({}, lambda: jpeg, lambda: None)
        self.assertEqual(result["analysis_width"], 1280)
        self.assertEqual(result["luma"]["near_white_fraction"], 0.5)
        self.assertEqual(result["luma"]["near_black_fraction"], 0.5)

    def test_histograms_and_thresholds_measure_pixels_not_a_scene_guess(self):
        pixels = np.zeros((60, 80, 3), dtype=np.uint8)
        pixels[:, 40:] = 255
        result = measure(pixels)
        self.assertEqual(result["luma"]["near_black_fraction"], 0.5)
        self.assertEqual(result["luma"]["near_white_fraction"], 0.5)
        self.assertEqual(result["luma"]["mean"], 0.5)
        for histogram in result["histogram"]["counts"].values():
            self.assertEqual(sum(histogram), 4800)
            self.assertEqual((histogram[0], histogram[-1]), (2400, 2400))
        self.assertGreater(result["edges"]["laplacian_variance"], 0)

    def test_selected_region_measures_framing_and_background_without_identity(self):
        pixels = np.full((100, 100, 3), 40, dtype=np.uint8)
        pixels[25:75, 25:75] = 200
        region = measure(pixels, [0.5, 0.5, 0.5, 0.5])["region"]
        self.assertEqual(region["framing"]["margins"], dict.fromkeys(("left", "top", "right", "bottom"), 0.25))
        self.assertAlmostEqual(region["subject_minus_background_luma"], 160 / 255, places=4)
        self.assertEqual(region["edges"]["laplacian_variance"], 0)
        self.assertIsNone(measure(pixels, [0.5, 0.5, 1, 1])["region"]["background_luma"])

    def test_region_reuses_the_exact_image_and_expires_without_another_capture(self):
        pixels = np.full((60, 80, 3), 100, dtype=np.uint8)
        jpeg = cv2.imencode(".jpg", pixels)[1].tobytes()
        capture = Mock(return_value=jpeg)
        check = Mock()
        analysis = PreviewAnalysis()
        with patch("opticnerve.companion.image_analysis.time.monotonic", return_value=100):
            first, image = analysis.run({}, capture, check)
            result, second_image = analysis.run({"frame_id": first["frame_id"], "region": [0.5, 0.5, 0.5, 0.5]}, capture, check)
        capture.assert_called_once()
        self.assertEqual(image, jpeg)
        self.assertIsNone(second_image)
        self.assertEqual(result["frame_id"], first["frame_id"])
        with (
            patch("opticnerve.companion.image_analysis.time.monotonic", return_value=111),
            self.assertRaisesRegex(ConfigError, "expired"),
        ):
            analysis.run({"frame_id": first["frame_id"], "region": [0.5, 0.5, 0.5, 0.5]}, capture, check)
        capture.assert_called_once()

    def test_change_metric_requires_recent_same_size_frames_and_is_not_a_blur_diagnosis(self):
        capture = Mock(
            side_effect=[cv2.imencode(".jpg", np.full((30, 40, 3), value, dtype=np.uint8))[1].tobytes() for value in (0, 255)]
        )
        analysis = PreviewAnalysis()
        with patch("opticnerve.companion.image_analysis.time.monotonic", return_value=100):
            first, _ = analysis.run({}, capture, lambda: None)
        with patch("opticnerve.companion.image_analysis.time.monotonic", return_value=100.5):
            second, _ = analysis.run({}, capture, lambda: None)
        self.assertIsNone(first["frame_change"])
        self.assertEqual(second["frame_change"]["mean_absolute_rgb_change"], 1)
        self.assertEqual(second["frame_change"]["interval_seconds"], 0.5)

    def test_invalid_region_and_vision_off_do_not_capture(self):
        camera = Mock()
        tools = CompanionTools(camera, "Mochi")
        with self.assertRaisesRegex(ConfigError, "image sharing"):
            tools.run("camera_analyze_frame", {})
        for args in ({"region": [0.5, 0.5, 1, 1]}, {"frame_id": "a", "region": [True, 0.5, 1, 1]}, {"other": 1}):
            with self.assertRaises(ConfigError):
                tools.run("camera_analyze_frame", args, vision="on-demand", check_vision=lambda: None)
        camera.picture.assert_not_called()

    def test_clear_during_capture_cannot_retain_an_obsolete_frame(self):
        analysis = PreviewAnalysis()

        def capture():
            analysis.clear()
            return cv2.imencode(".jpg", np.zeros((30, 40, 3), dtype=np.uint8))[1].tobytes()

        with self.assertRaisesRegex(ConfigError, "changed"):
            analysis.run({}, capture, lambda: None)
        self.assertIsNone(analysis._frame)
