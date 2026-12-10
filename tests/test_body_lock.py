import importlib.util
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock, patch

from opticnerve import cli
from opticnerve.body import body_lock

from .helpers import CAMERA_ENV, temp_home

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_VISION = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
BUSY = "Another controller is using the camera"


def run_cli(argv: List[str]) -> Tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class BodyLockTests(unittest.TestCase):
    def test_only_one_controller_holds_the_body(self):
        with temp_home():
            with body_lock("") as path:
                with self.assertRaises(RuntimeError) as caught:
                    with body_lock(""):
                        pass
                self.assertIn(BUSY, str(caught.exception))
                self.assertIn(str(path), str(caught.exception))
            with body_lock(""):
                pass

    def test_each_camera_has_its_own_body(self):
        with temp_home():
            with body_lock("") as env_camera:
                with body_lock("office") as office:
                    self.assertNotEqual(office, env_camera)
                    self.assertEqual(office.name, "body-office.lock")
                    with self.assertRaisesRegex(RuntimeError, BUSY):
                        with body_lock("office"):
                            pass

    def test_a_lock_held_by_another_process_blocks_this_one(self):
        child = (
            "import sys\n"
            "from opticnerve.body import body_lock\n"
            "with body_lock(''):\n"
            "    print('locked', flush=True)\n"
            "    sys.stdin.read()\n"
        )
        with temp_home():
            holder = subprocess.Popen(
                [sys.executable, "-c", child],
                cwd=REPO_ROOT,
                env=dict(os.environ),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                self.assertEqual(holder.stdout.readline().strip(), b"locked")
                with self.assertRaisesRegex(RuntimeError, BUSY):
                    with body_lock(""):
                        pass
            finally:
                holder.communicate(timeout=30)
            self.assertEqual(holder.returncode, 0)
            with body_lock(""):
                pass


class CommandsTakeTheBodyLockTests(unittest.TestCase):
    """pet, hatch, games and realtime on the real camera refuse to start while another one runs."""

    def test_pet_and_hatch_fail_fast_before_opening_the_camera(self):
        with temp_home(CAMERA_ENV), patch("opticnerve.commands.pet.Body") as body_class:
            with body_lock(""):
                for argv in (["pet"], ["hatch"]):
                    with self.subTest(argv=argv):
                        code, _, stderr = run_cli(argv)
                        self.assertEqual(code, 1, stderr)
                        self.assertIn(BUSY, stderr)
            body_class.assert_not_called()

    def test_pet_and_hatch_rehearsals_do_not_need_the_lock(self):
        engine = MagicMock()
        engine.return_value.run.return_value = {"reason": "duration"}
        with (
            temp_home(CAMERA_ENV),
            patch("opticnerve.commands.pet.RecordingBody") as recording,
            patch("opticnerve.commands.pet.PetEngine", engine),
            patch("opticnerve.commands.pet.hatch", return_value={"hatched": True}),
        ):
            with body_lock(""):
                for argv in (["pet", "--dry-run", "--no-video", "--no-audio"], ["hatch", "--dry-run"]):
                    with self.subTest(argv=argv):
                        code, _, stderr = run_cli(argv)
                        self.assertEqual(code, 0, stderr)
            self.assertEqual(recording.call_count, 2)

    @unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
    def test_a_live_game_fails_fast_while_the_pet_runs(self):
        with (
            temp_home(CAMERA_ENV),
            patch("opticnerve.commands.games.build_detector"),
            patch("opticnerve.commands.games.Body") as body_class,
        ):
            with body_lock(""):
                code, _, stderr = run_cli(["game", "red-light"])
            self.assertEqual(code, 1, stderr)
            self.assertIn(BUSY, stderr)
            body_class.assert_not_called()

    def test_realtime_fails_fast_unless_it_is_a_full_rehearsal(self):
        reached = RuntimeError("past the body lock")
        with (
            temp_home({**CAMERA_ENV, "GEMINI_API_KEY": "test-key"}),
            patch("opticnerve.realtime.require_websockets_connect"),
            patch("opticnerve.body.Body", side_effect=reached) as body_class,
            patch("opticnerve.body.RecordingBody", side_effect=reached) as recording_class,
        ):
            with body_lock(""):
                # --local-audio alone still moves the real head; --dry-run-body alone still uses the camera speaker.
                for flags in ([], ["--local-audio"], ["--dry-run-body"]):
                    with self.subTest(flags=flags):
                        code, _, stderr = run_cli(["realtime", *flags])
                        self.assertEqual(code, 1, stderr)
                        self.assertIn(BUSY, stderr)
                body_class.assert_not_called()
                recording_class.assert_not_called()
                code, _, stderr = run_cli(["realtime", "--dry-run-body", "--local-audio"])
                self.assertEqual(code, 1, stderr)
                self.assertIn("past the body lock", stderr)


if __name__ == "__main__":
    unittest.main()
