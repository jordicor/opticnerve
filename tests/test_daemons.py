import argparse
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from opticnerve import daemons
from opticnerve.body import body_lock
from opticnerve.config import Config
from opticnerve.wake import resolve_wake_options

from .helpers import CAMERA_ENV, temp_home

DAEMON_ENV = {
    **CAMERA_ENV,
    "OPTICNERVE_STT_URL": "http://127.0.0.1:8000/v1/audio/transcriptions",
    "AURVEK_BASE_URL": "http://127.0.0.1:7789",
    "AURVEK_DEVICE_TOKEN": "avd_test-token",
}


def records_then_fails(error: BaseException):
    """ffmpeg stand-in: writes part of the segment, then is interrupted or fails."""

    def fake_listen(config, out, seconds, stream, audio_source):
        Path(out).write_bytes(b"RIFF partial room audio")
        raise error

    return fake_listen


def run_listen_daemon(config: Config) -> None:
    wake = resolve_wake_options(config, argparse.Namespace())
    daemons.listen_daemon(config, 8, 10, None, None, None, None, None, False, True, 0.012, 0.05, wake)


def run_aurvek_daemon(config: Config, *, dry_run: bool = False, no_speak: bool = False, action_dry_run: bool = False) -> None:
    wake = resolve_wake_options(config, argparse.Namespace())
    daemons.aurvek_daemon(
        config, 8, 10, None, None, None, None, None, dry_run, True, 0.012, 0.05, wake, None, no_speak, action_dry_run, None, 1.0
    )


class DaemonSegmentTests(unittest.TestCase):
    def test_aurvek_reserves_the_camera_only_when_it_can_speak(self):
        with (
            temp_home(DAEMON_ENV),
            body_lock(""),
            patch.object(daemons, "listen", side_effect=KeyboardInterrupt) as listen,
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
        ):
            config = Config.load()
            with self.assertRaisesRegex(RuntimeError, "Another controller"):
                run_aurvek_daemon(config)
            run_aurvek_daemon(config, dry_run=True)
            listen.assert_not_called()
            run_aurvek_daemon(config, no_speak=True)
            run_aurvek_daemon(config, action_dry_run=True)
            self.assertEqual(listen.call_count, 2)

    def test_no_room_recording_is_left_behind_when_recording_stops(self):
        for run in (run_listen_daemon, run_aurvek_daemon):
            for error in (KeyboardInterrupt(), RuntimeError("ffmpeg failed")):
                with self.subTest(daemon=run.__name__, error=type(error).__name__), temp_home(DAEMON_ENV) as home:
                    with (
                        patch.object(daemons, "listen", side_effect=records_then_fails(error)) as listen,
                        redirect_stderr(io.StringIO()),
                    ):
                        if isinstance(error, KeyboardInterrupt):
                            # Ctrl-C is how the daemons are stopped: they report it and return.
                            run(Config.load())
                        else:
                            with self.assertRaisesRegex(RuntimeError, "ffmpeg failed"):
                                run(Config.load())
                    self.assertEqual(listen.call_count, 1)
                    self.assertEqual(sorted((home / "runtime").glob("*.wav")), [])


if __name__ == "__main__":
    unittest.main()
