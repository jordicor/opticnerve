import importlib.util
import os
import unittest
from pathlib import Path
from typing import List
from unittest.mock import patch

from opticnerve import paths, vision
from opticnerve.config import Config

from .helpers import temp_home

HAS_VISION = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None

if HAS_VISION:
    import numpy as np

NON_ASCII = "José 田中"


def frame_dirs() -> List[Path]:
    return [item for item in paths.runtime_dir().iterdir() if item.name.startswith("detect-")]


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class DetectTests(unittest.TestCase):
    def image(self) -> "np.ndarray":
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[20:60, 40:100] = (40, 200, 120)
        return frame

    def detect_file(self, path: Path) -> dict:
        return vision.detect_file(str(path), "motion", 1.0, 160, 25, 500, None)

    def test_an_unreadable_frame_is_an_error_naming_the_file(self):
        with temp_home() as home:
            good, bad = home / "frame-0001.jpg", home / "frame-0002.jpg"
            vision.write_image(good, self.image())
            bad.write_bytes(b"not a jpeg")
            with self.assertRaisesRegex(RuntimeError, "frame-0002.jpg"):
                vision.analyze_detection_frames(vision.require_cv2(), [good, bad], "motion", 1.0, 25, 500, None, {})

    def test_images_and_frames_under_non_ascii_paths_are_analyzed(self):
        # cv2.imread / cv2.imwrite cannot open such paths on Windows (C:\Users\José\...).
        with temp_home() as home, patch.dict(os.environ, {paths.HOME_ENV: str(home / NON_ASCII)}):
            paths.set_home(None)
            source = home / NON_ASCII / "input.png"
            source.parent.mkdir(parents=True)
            vision.write_image(source, self.image())
            out = home / NON_ASCII / "annotated.jpg"
            result = vision.detect_file(str(source), "motion", 1.0, 160, 25, 500, str(out))
            self.assertEqual(result["frames_processed"], 1)
            self.assertFalse(result["detected"])
            self.assertEqual(vision.read_image(source).shape, (90, 160, 3))
            self.assertEqual(frame_dirs(), [])

    def test_ctrl_c_while_capturing_removes_the_frames(self):
        def capture_then_interrupt(cmd, timeout=None):
            Path(cmd[-1].replace("%04d", "0001")).write_bytes(b"jpeg")
            raise KeyboardInterrupt

        with temp_home() as home:
            clip = home / "clip.mp4"
            clip.write_bytes(b"")
            with patch.object(vision, "run_checked", side_effect=capture_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    vision.detect_local(Config.load(), "motion", 2.0, None, f"file:{clip}", 1.0, 160, 25, 500, None)
            self.assertEqual(frame_dirs(), [])

    def test_ctrl_c_while_analyzing_a_single_image_removes_the_frame(self):
        with temp_home() as home:
            source = home / "input.png"
            vision.write_image(source, self.image())
            with patch.object(vision, "analyze_detection_frames", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.detect_file(source)
            self.assertEqual(frame_dirs(), [])

    def test_unwritable_annotation_extension_is_an_error(self):
        with temp_home() as home:
            with self.assertRaisesRegex(RuntimeError, "Could not encode the image"):
                vision.write_image(home / "annotated.unknown", self.image())


if __name__ == "__main__":
    unittest.main()
