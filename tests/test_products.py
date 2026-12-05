import dataclasses
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from opticnerve import __version__, cli, setup_wizard
from opticnerve.commands.live import live_cameras
from opticnerve.errors import ConfigError
from opticnerve.products import ProductProfile

from .helpers import temp_home


class ProductTests(unittest.TestCase):
    def profile(self, toolset):
        return ProductProfile(
            name="recorder" if toolset == "recording" else "homepet",
            version="0.1.0",
            engine_version=__version__,
            description="Fixture product",
            toolset=toolset,
            persona="buddy" if toolset == "recording" else "kawaii",
            default_name="Fixture",
            instructions={"en": "Product instructions", "es": "Instrucciones del producto"},
        )

    def test_product_start_uses_existing_handlers_and_keeps_all_core_commands(self):
        for toolset, module, name, args in (
            ("recording", "companion", "cmd_companion", ["--gateway"]),
            ("home", "live", "cmd_live", ["--proactive-vision"]),
        ):
            with (
                self.subTest(toolset=toolset),
                temp_home(),
                patch(f"opticnerve.commands.{module}.{name}", return_value=0) as handler,
            ):
                profile = self.profile(toolset)
                self.assertEqual(cli.main(["start", *args], product=profile), 0)
                config, parsed = handler.call_args.args
                self.assertEqual(parsed.command, profile.entry_command)
                if toolset == "home":
                    self.assertTrue(parsed.proactive_vision)
                self.assertEqual(config.persona, profile.persona)
                self.assertEqual(config.pet_name, "Fixture")
                self.assertEqual(config.product_instructions, "Product instructions")
                parser = cli.build_parser(profile)
                self.assertEqual(parser.parse_args(["game", "list"]).command, "game")

    def test_configured_persona_and_name_are_preserved(self):
        with temp_home({"OPTICNERVE_PERSONA": "serious", "OPTICNERVE_PET_NAME": "Chosen"}):
            with patch("opticnerve.commands.companion.cmd_companion", return_value=0) as handler:
                cli.main(["start", "--gateway"], product=self.profile("recording"))
            config = handler.call_args.args[0]
            self.assertEqual((config.persona, config.pet_name), ("serious", "Chosen"))

    def test_product_voice_defaults_keep_language_and_user_choices(self):
        profile = dataclasses.replace(self.profile("recording"), elevenlabs_voice_ids={"en": "A" * 20})
        for env, english, spanish in (
            ({}, "A" * 20, ""),
            ({"ELEVENLABS_VOICE_ID_ES": "B" * 20}, "A" * 20, "B" * 20),
            ({"ELEVENLABS_VOICE_ID_EN": "B" * 20}, "B" * 20, ""),
            ({"ELEVENLABS_VOICE_ID": "C" * 20}, "C" * 20, "C" * 20),
            ({"ELEVENLABS_VOICE_ID": "C" * 20, "ELEVENLABS_VOICE_ID_EN": "B" * 20}, "B" * 20, "C" * 20),
        ):
            with (
                self.subTest(env=env),
                temp_home(env),
                patch("opticnerve.commands.companion.cmd_companion", return_value=0) as handler,
            ):
                self.assertEqual(cli.main(["start", "--gateway"], product=profile), 0)
                config = handler.call_args.args[0]
                self.assertEqual(config.default_elevenlabs_voice("en"), english)
                self.assertEqual(config.default_elevenlabs_voice("es"), spanish)

    def test_product_voice_map_is_validated_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            for voice_ids in ({"english": "A" * 20}, {"en": "not-an-id"}, ["A" * 20]):
                data = dataclasses.asdict(self.profile("recording"))
                data["elevenlabs_voice_ids"] = voice_ids
                data["app_languages"] = []
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.subTest(voice_ids=voice_ids), self.assertRaisesRegex(ConfigError, "elevenlabs_voice_ids"):
                    ProductProfile.load(path)

    def test_setup_displays_the_name_and_persona_the_product_will_use(self):
        for toolset, module, handler_name in (("home", "live", "cmd_live"), ("recording", "companion", "cmd_companion")):
            profile = self.profile(toolset)
            prompts = {}

            def answer(label, default, validator):
                prompts[label] = default
                return "fixture-user" if label == "Camera Account username" else default

            with (
                self.subTest(toolset=toolset),
                temp_home(),
                redirect_stdout(io.StringIO()) as output,
                patch.object(setup_wizard, "_ask_host", return_value="192.0.2.10"),
                patch.object(setup_wizard, "_ask_store", return_value="file"),
                patch.object(setup_wizard, "_ask_password", return_value="fixture-password"),
                patch.object(setup_wizard, "_ask_secret", return_value=""),
                patch.object(setup_wizard, "_ask_persona", side_effect=lambda default: default),
                patch.object(setup_wizard, "_ask_valid", side_effect=answer),
                patch.object(setup_wizard, "require_terminal"),
                patch.object(setup_wizard, "setup_hearing"),
            ):
                self.assertEqual(cli.main(["setup", "--no-test"], product=profile), 0)
                with patch(f"opticnerve.commands.{module}.{handler_name}", return_value=0) as handler:
                    argv = ["start", "--gateway"] if toolset == "recording" else ["start"]
                    self.assertEqual(cli.main(argv, product=profile), 0)
                config = handler.call_args.args[0]
                self.assertEqual(prompts["Pet name"], config.pet_name)
                self.assertEqual(config.pet_name, profile.default_name)
                self.assertEqual(config.persona, profile.persona)
                self.assertIn(f"{profile.name} sound hello", output.getvalue())
                self.assertNotIn("opticnerve sound hello", output.getvalue())

    def test_wrong_engine_release_fails_before_cli_or_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(dataclasses.asdict(dataclasses.replace(self.profile("home"), engine_version="99.0"))))
            with self.assertRaisesRegex(ConfigError, "requires Opticnerve 99.0"):
                ProductProfile.load(path)

    def test_place_keeps_product_defaults_and_instructions_on_every_camera(self):
        with temp_home() as home:
            (home / "cameras.json").write_text(
                json.dumps(
                    {
                        "patio": {"host": "camera.example.net", "place": "home"},
                        "hall": {"host": "another.example.net", "place": "home"},
                    }
                )
            )
            with patch("opticnerve.commands.live.cmd_live", return_value=0) as handler:
                cli.main(["start", "--place", "home"], product=self.profile("home"))
            config, args = handler.call_args.args
            cameras = live_cameras(config, args)
            self.assertEqual(len(cameras), 2)
            for camera in cameras:
                self.assertEqual(camera.pet_name, "Fixture")
                self.assertEqual(camera.persona, "kawaii")
                self.assertEqual(camera.product_instructions, "Product instructions")

    def test_product_help_and_version_keep_the_product_name(self):
        with temp_home(), redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as stopped:
            cli.main(["--version"], product=self.profile("recording"))
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn("recorder 0.1.0 (Opticnerve", output.getvalue())
