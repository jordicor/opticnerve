import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from opticnerve import __version__, container
from opticnerve.errors import ConfigError
from opticnerve.products import ProductProfile

PROFILE = ProductProfile(
    name="homepet",
    version="0.1.0",
    engine_version=__version__,
    description="Fixture product",
    toolset="home",
    persona="kawaii",
    default_name="Fixture",
    instructions={"en": "Product instructions", "es": "Instrucciones del producto"},
)


class ContainerTests(unittest.TestCase):
    def test_global_options_and_custom_binary_reach_relay_startup(self):
        for binary in ("", "/custom/go2rtc"):
            config = SimpleNamespace(go2rtc_bin=binary, secret_values=lambda: [])
            argv = ["--home", "/fixture/home", "--camera", "salon", "--persona", "guardian", "start"]
            with (
                self.subTest(binary=binary),
                patch.object(container.paths, "set_home") as home,
                patch.object(container.cli, "load_config", return_value=config) as load,
                patch.object(container.go2rtc_manager, "install") as install,
                patch.object(container.go2rtc_manager, "start") as start,
                patch.object(container.go2rtc_manager, "stop") as stop,
                patch.object(container.cli, "main", return_value=0) as run,
            ):
                self.assertEqual(container.main(PROFILE, argv), 0)
                home.assert_called_once_with("/fixture/home")
                self.assertEqual(load.call_args.args[0].camera, "salon")
                self.assertEqual(load.call_args.args[0].persona, "guardian")
                self.assertEqual(install.call_count, 0 if binary else 1)
                start.assert_called_once_with(config)
                stop.assert_called_once_with(config)
                self.assertEqual(run.call_args.args[0], argv)
                self.assertIs(run.call_args.kwargs["product"], PROFILE)

    def test_only_what_plays_through_the_camera_speaker_starts_the_relay(self):
        parser = container.cli.build_parser(PROFILE)
        cases = {
            ("start",): True,
            ("start", "--mute"): False,
            ("sound", "hello"): True,
            ("say", "hi"): True,
            ("game", "red-light"): True,
            ("game", "red-light", "--dry-run"): False,
            ("game", "list"): False,
            ("realtime", "--local-audio"): False,
            ("babble", "hi", "--no-send"): False,
            ("stop-audio",): False,
            ("probe-echo",): True,
            ("mcp",): True,
            ("mcp", "--dry-run"): False,
            ("setup",): False,
            ("doctor",): False,
        }
        for argv, relay in cases.items():
            with self.subTest(argv=argv):
                self.assertIs(container.plays_through_camera(parser.parse_args(list(argv))), relay)

    def test_a_one_shot_sound_plays_out_before_the_relay_stops(self):
        config = SimpleNamespace(go2rtc_bin="/custom/go2rtc", secret_values=lambda: [])
        for argv, waits in ((["sound", "hello"], True), (["start"], False)):
            with (
                self.subTest(argv=argv),
                patch.object(container.paths, "set_home"),
                patch.object(container.cli, "load_config", return_value=config),
                patch.object(container.go2rtc_manager, "start"),
                patch.object(container.go2rtc_manager, "stop"),
                patch.object(container.speaker, "wait_for_playback") as wait,
                patch.object(container.cli, "main", return_value=0),
            ):
                self.assertEqual(container.main(PROFILE, argv), 0)
                self.assertEqual(wait.called, waits)

    def test_the_relay_stops_when_the_session_is_interrupted(self):
        config = SimpleNamespace(go2rtc_bin="/custom/go2rtc", secret_values=lambda: [])
        with (
            patch.object(container.paths, "set_home"),
            patch.object(container.cli, "load_config", return_value=config),
            patch.object(container.go2rtc_manager, "start"),
            patch.object(container.go2rtc_manager, "stop") as stop,
            patch.object(container.cli, "main", side_effect=KeyboardInterrupt),
        ):
            with self.assertRaises(KeyboardInterrupt):
                container.main(PROFILE, ["start"])
        stop.assert_called_once_with(config)

    def test_help_and_non_session_commands_do_not_prepare_relay(self):
        with patch.object(container.cli, "load_config") as load, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as exit:
                container.main(PROFILE, ["--camera", "salon", "start", "--help"])
            self.assertEqual(exit.exception.code, 0)
            with patch.object(container.cli, "main", return_value=0):
                self.assertEqual(container.main(PROFILE, ["setup"]), 0)
            load.assert_not_called()

    def test_relay_failure_stops_session_and_masks_secrets(self):
        config = SimpleNamespace(go2rtc_bin="", secret_values=lambda: ["fixture-secret"])
        with (
            patch.object(container.paths, "set_home"),
            patch.object(container.cli, "load_config", return_value=config),
            patch.object(container.go2rtc_manager, "install", side_effect=ConfigError("fixture-secret failed")),
            patch.object(container.go2rtc_manager, "start") as start,
            patch.object(container.cli, "main") as run,
            contextlib.redirect_stderr(io.StringIO()) as error,
        ):
            self.assertEqual(container.main(PROFILE, ["start"]), 2)
            start.assert_not_called()
            run.assert_not_called()
            self.assertNotIn("fixture-secret", error.getvalue())
            self.assertEqual(container.main(PROFILE, ["--debug", "start"]), 2)
            self.assertIn("Traceback", error.getvalue())
            self.assertNotIn("fixture-secret", error.getvalue())


if __name__ == "__main__":
    unittest.main()
