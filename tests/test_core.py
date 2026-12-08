import inspect
import io
import json
import os
import threading
import time
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from opticnerve import paths
from opticnerve.cli import build_parser, load_config
from opticnerve.config import Config, parse_instant, resolve_out
from opticnerve.errors import ConfigError
from opticnerve.expressions import express
from opticnerve.gestures import (
    NET_ZERO_TOLERANCE,
    load_gestures,
    net_displacement,
    play_gesture,
    resolve_gesture_steps,
)
from opticnerve.media import parse_media_source
from opticnerve.personas import Emotion, list_personas, load_persona
from opticnerve.pet.rules import time_in_window
from opticnerve.ptz import (
    MoveInterrupted,
    PositionSpace,
    PtzSession,
    configured_service_address,
    make_patrol_scan,
    make_scan,
    onvif_camera_class,
    position_space,
    require_onvif,
)
from opticnerve.security import mask_secret
from opticnerve.speaker import (
    SpeakerPacer,
    go2rtc_api_password_path,
    go2rtc_auth,
    go2rtc_config_path,
    go2rtc_status,
    send_audio_go2rtc,
    write_go2rtc_config,
)

from .helpers import CAMERA_ENV, ctrl_c_while_main_waits, frozen_datetime, temp_home

# Gestures that intentionally end somewhere else (turning around, or the sleep/wake pair).
NOT_NET_ZERO = {"look-behind", "fall-asleep", "wake-up"}


class SecurityTests(unittest.TestCase):
    def test_masks_userinfo_with_and_without_colon(self):
        self.assertEqual(mask_secret("rtsp://user:pass@192.0.2.1:554/stream1"), "rtsp://***@192.0.2.1:554/stream1")
        self.assertEqual(mask_secret("tapo://cloud%40pass@192.0.2.1"), "tapo://***@192.0.2.1")
        self.assertEqual(mask_secret("see tapo://admin:ABCDEF@192.0.2.1 now"), "see tapo://***@192.0.2.1 now")

    def test_masks_raw_passwords_with_url_delimiters(self):
        # Old configs and hand-written sources can still contain unescaped URL delimiters.
        for raw in ("p@ss", "ab/cd", "a?b#c", "x:y@z/w", 'pa\\"ss'):
            with self.subTest(raw=raw):
                masked = mask_secret(f'url="tapo://{raw}@192.0.2.1" next=1')
                self.assertEqual(masked, 'url="tapo://***@192.0.2.1" next=1')
        self.assertEqual(
            mask_secret("rtsp://u:p@192.0.2.1/a rtsp://v:q@192.0.2.2/b"), "rtsp://***@192.0.2.1/a rtsp://***@192.0.2.2/b"
        )

    def test_leaves_plain_urls_and_paths_alone(self):
        for value in ("http://127.0.0.1:1984/api/streams", r"C:\Users\someone\file.mp3", "user@example.test"):
            self.assertEqual(mask_secret(value), value)

    def test_masks_aurvek_tokens(self):
        self.assertEqual(mask_secret("Bearer avd_abc-123"), "Bearer avd_***")


class ConfigTests(unittest.TestCase):
    def test_default_voice_alias_resolves_to_voice_id(self):
        with temp_home({"ELEVENLABS_API_KEY": "key", "ELEVENLABS_VOICE_ID": "A" * 20}):
            config = Config.load()
            self.assertEqual(config.resolve_voice_id(None), "A" * 20)
            self.assertEqual(config.resolve_voice_id("default"), "A" * 20)
            self.assertEqual(config.resolve_voice_id("B" * 20), "B" * 20)

    def test_unknown_voice_alias_fails_instead_of_reaching_elevenlabs(self):
        with temp_home({"ELEVENLABS_API_KEY": "key", "ELEVENLABS_VOICE_ID": "A" * 20}):
            config = Config.load()
            with self.assertRaisesRegex(ConfigError, "Unknown voice 'excited'"):
                config.resolve_voice_id("excited")

    def test_language_voice_overrides_shared_voice_without_affecting_other_languages(self):
        with temp_home(
            {
                "ELEVENLABS_API_KEY": "key",
                "ELEVENLABS_VOICE_ID": "A" * 20,
                "ELEVENLABS_VOICE_ID_EN": "B" * 20,
                "ELEVENLABS_VOICE_ID_ES": "C" * 20,
                "OPTICNERVE_LANGUAGE": "es",
            }
        ):
            config = Config.load()
            self.assertEqual(config.resolve_voice_id(), "C" * 20)
            self.assertEqual(config.default_elevenlabs_voice("en"), "B" * 20)
            self.assertEqual(config.default_elevenlabs_voice("ja"), "A" * 20)
            self.assertEqual(config.resolve_voice_id("D" * 20), "D" * 20)

    def test_unconfigured_language_never_uses_another_languages_voice(self):
        with temp_home({"ELEVENLABS_API_KEY": "key", "ELEVENLABS_VOICE_ID_EN": "A" * 20, "OPTICNERVE_LANGUAGE": "es"}):
            config = Config.load()
            self.assertEqual(config.default_elevenlabs_voice(), "")
            with self.assertRaisesRegex(ConfigError, "ELEVENLABS_VOICE_ID_ES"):
                config.resolve_voice_id()
            # A direct choice works without requiring an unrelated default voice.
            self.assertEqual(config.resolve_voice_id("B" * 20), "B" * 20)

    def test_language_voice_configuration_rejects_typos_and_invalid_ids(self):
        for variable, value, message in (
            ("ELEVENLABS_VOICE_ID_ENG", "A" * 20, "unknown ElevenLabs language"),
            ("ELEVENLABS_VOICE_ID_EN", "not-an-id", "20-character"),
        ):
            with self.subTest(variable=variable), temp_home({variable: value}), self.assertRaisesRegex(ConfigError, message):
                Config.load()

    def test_typo_in_boolean_env_fails_fast(self):
        with temp_home({"OPTICNERVE_GO2RTC_LAN": "ture"}):
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_GO2RTC_LAN must be a boolean"):
                Config.load()

    def test_bad_number_names_the_variable(self):
        with temp_home({"OPTICNERVE_WAKE_THRESHOLD": "high"}):
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_WAKE_THRESHOLD"):
                Config.load()

    def test_dotenv_is_read_from_bridge_home(self):
        with temp_home() as home:
            (home / ".env").write_text("OPTICNERVE_HOST=192.0.2.44\nOPTICNERVE_LANGUAGE=es\n", encoding="utf-8")
            config = Config.load()
            self.assertEqual(config.host, "192.0.2.44")
            self.assertEqual(config.language, "es")
            self.assertEqual(config.output_dir, home / "captures")

    def test_password_file_is_relative_to_home(self):
        with temp_home() as home:
            (home / "cam.txt").write_text("secret\n", encoding="utf-8")
            (home / "cameras.json").write_text(
                json.dumps({"office": {"host": "192.0.2.5", "user": "u", "password_file": "cam.txt"}}),
                encoding="utf-8",
            )
            self.assertEqual(Config.load("office").camera_password, "secret")

    def test_a_profile_behind_a_port_forward_uses_its_own_ports(self):
        with temp_home() as home:
            (home / "cam.txt").write_text("secret\n", encoding="utf-8")
            profile = {"host": "cam.example.net", "user": "u", "password_file": "cam.txt"}
            (home / "cameras.json").write_text(
                json.dumps({"away": {**profile, "rtsp_port": 41823, "onvif_port": 46271}, "home": profile}),
                encoding="utf-8",
            )
            away = Config.load("away")
            self.assertEqual((away.rtsp_port, away.onvif_port), (41823, 46271))
            self.assertEqual(away.rtsp_url("stream2"), "rtsp://u:secret@cam.example.net:41823/stream2")
            home_camera = Config.load("home")
            self.assertEqual((home_camera.rtsp_port, home_camera.onvif_port), (554, 2020))

    def test_each_camera_keeps_the_clock_of_its_place(self):
        env = {**CAMERA_ENV, "OPTICNERVE_TIMEZONE": "America/New_York", "OPTICNERVE_QUIET_HOURS": "22:00-08:00"}
        with temp_home(env) as home:
            (home / "cameras.json").write_text(
                json.dumps(
                    {
                        "mollet": {"host": "192.0.2.11", "user": "v", "timezone": "Europe/Madrid"},
                        "here": {"host": "192.0.2.12", "user": "w"},
                    }
                ),
                encoding="utf-8",
            )
            miami, mollet = Config.load(), Config.load("mollet")
            self.assertIsNone(Config.load("here").time_zone, "a profile does not take the .env camera's zone")
            with patch("opticnerve.config.datetime", frozen_datetime(datetime(2026, 11, 21, 23, 30, tzinfo=timezone.utc))):
                self.assertEqual(mollet.now().isoformat(), "2026-11-22T00:30:00+01:00")
                self.assertEqual(miami.now().isoformat(), "2026-11-21T18:30:00-05:00")
                self.assertTrue(time_in_window(mollet.minute_of_day(), mollet.quiet_hours), "00:30 in Mollet")
                self.assertFalse(time_in_window(miami.minute_of_day(), miami.quiet_hours), "18:30 in Miami")
            (home / "cameras.json").write_text(
                json.dumps({"mollet": {"host": "192.0.2.11", "user": "v", "timezone": "Europe/Mollet"}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ConfigError, "Unknown time zone 'Europe/Mollet' in camera profile 'mollet'"):
                Config.load("mollet")
            (home / "cameras.json").write_text(
                json.dumps({"mollet": {"host": "192.0.2.11", "timezone": False}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ConfigError, "time zone in camera profile 'mollet' must be an IANA name"):
                Config.load("mollet")

    def test_times_of_a_place_compare_right_when_the_clocks_go_back(self):
        # 25 October 2026 in Mollet: 03:00 summer time becomes 02:00 winter time, so 02:05 comes twice.
        with temp_home({**CAMERA_ENV, "OPTICNERVE_TIMEZONE": "Europe/Madrid"}):
            mollet = Config.load()
        with patch("opticnerve.config.datetime", frozen_datetime(datetime(2026, 10, 25, 0, 55, tzinfo=timezone.utc))):
            noted = mollet.now()
        due = parse_instant((noted + timedelta(minutes=10)).isoformat(timespec="seconds"), "test")
        with patch("opticnerve.config.datetime", frozen_datetime(datetime(2026, 10, 25, 1, 5, tzinfo=timezone.utc))):
            later = mollet.now()
        self.assertEqual((noted.isoformat(), later.isoformat()), ("2026-10-25T02:55:00+02:00", "2026-10-25T02:05:00+01:00"))
        self.assertLessEqual(due, later, "ten minutes after 02:55 summer time is 02:05 winter time")
        self.assertEqual(later - noted, timedelta(minutes=10))

    def test_a_stored_time_without_its_offset_is_refused_with_the_file(self):
        self.assertEqual(parse_instant("2026-11-21T23:55+01:00", "x").utcoffset(), timedelta(hours=1))
        with self.assertRaisesRegex(ConfigError, r"turns\.jsonl: the time '2026-11-21T23:55' has no UTC offset"):
            parse_instant("2026-11-21T23:55", "turns.jsonl")
        with self.assertRaisesRegex(ConfigError, "is not an ISO 8601 time"):
            parse_instant("yesterday", "turns.jsonl")

    def test_aurvek_requires_https_outside_loopback(self):
        env = {"AURVEK_BASE_URL": "http://aurvek.example.test", "AURVEK_DEVICE_TOKEN": "avd_token"}
        with temp_home(env):
            with self.assertRaisesRegex(ConfigError, "https"):
                Config.load().require_aurvek()
        with temp_home({**env, "AURVEK_BASE_URL": "http://127.0.0.1:7789"}):
            Config.load().require_aurvek()

    def test_cli_overrides_persona_language_and_speech(self):
        with temp_home():
            args = build_parser().parse_args(["--persona", "serious", "--language", "es", "--speech", "voice", "gesture-list"])
            config = load_config(args)
            self.assertEqual((config.persona, config.language, config.speech), ("serious", "es", "voice"))

    def test_global_language_reaches_listening_commands_and_stt_language_is_separate(self):
        commands = (
            ["converse", "--text", "hi"],
            ["aurvek-converse", "--text", "hi"],
            ["aurvek-daemon"],
            ["listen-daemon"],
            ["hear"],
            ["transcribe", "clip.wav"],
            ["stt-check"],
        )
        with temp_home():
            for command in commands:
                with self.subTest(command=command[0]):
                    args = build_parser().parse_args(["--persona", "buddy", "--language", "es", *command])
                    self.assertEqual((load_config(args).language, args.stt_language), ("es", None))
                    args = build_parser().parse_args([*command[:1], "--stt-language", "fr", *command[1:]])
                    self.assertEqual((load_config(args).language, args.stt_language), ("en", "fr"))
            # The old subcommand --language silently replaced the persona language.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_parser().parse_args(["converse", "--language", "fr", "--text", "hi"])

    def test_secret_files_must_be_utf8_and_may_start_with_a_bom(self):
        with temp_home() as home:
            (home / "cameras.json").write_text(
                json.dumps({"office": {"host": "192.0.2.5", "user": "u", "password_file": "cam.txt"}}),
                encoding="utf-8",
            )
            secret_file = home / "cam.txt"
            # What Windows PowerShell 5.1 writes with Out-File -Encoding utf8, and with '>'.
            secret_file.write_bytes("s3cret\r\n".encode("utf-8-sig"))
            self.assertEqual(Config.load("office").camera_password, "s3cret")
            secret_file.write_bytes("s3cret\r\n".encode("utf-16"))
            with self.assertRaisesRegex(ConfigError, "Camera password_file must be saved as UTF-8 text"):
                Config.load("office")
            secret_file.write_bytes("s3cret".encode("utf-16-le"))
            with self.assertRaisesRegex(ConfigError, "must be saved as UTF-8 text"):
                Config.load("office")
            secret_file.write_bytes(b"\n")
            with self.assertRaisesRegex(ConfigError, "Camera password_file is empty"):
                Config.load("office")


class PathsTests(unittest.TestCase):
    def test_automatic_captures_in_the_same_clock_tick_get_distinct_paths(self):
        with temp_home(), patch("opticnerve.proc.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 2, 3, 4, 5)
            config = Config.load()
            first = resolve_out(config, None, ".jpg", "snapshot")
            second = resolve_out(config, None, ".jpg", "snapshot")
            self.assertNotEqual(first, second)

    def test_each_place_keeps_its_conversations_and_each_camera_its_transcript(self):
        from opticnerve.talk import TalkMemory

        with temp_home() as home:
            (home / "cameras.json").write_text(json.dumps({"office": {"host": "192.0.2.11"}}), encoding="utf-8")
            here, office = TalkMemory.of(Config.load("")), TalkMemory.of(Config.load("office"))
            self.assertEqual(
                (here.path, office.path), (home / "places" / "home" / "memory.db", home / "places" / "office" / "memory.db")
            )
            self.assertEqual(paths.transcript_file(""), home / "runtime" / "transcript.jsonl")
            self.assertEqual(paths.transcript_file("office"), home / "runtime" / "transcript-office.jsonl")

    def test_macos_default_home_avoids_application_support(self):
        # go2rtc cannot play files under '~/Library/Application Support' (a space in the path).
        with temp_home():
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": "/xdg-config"}):
                self.assertEqual(paths.default_home("darwin"), Path("/xdg-config") / paths.APP_NAME)
            os.environ.pop("XDG_CONFIG_HOME", None)
            self.assertEqual(paths.default_home("darwin"), Path.home() / ".config" / paths.APP_NAME)


class SpeakerTests(unittest.TestCase):
    def play_spaced_clip(self, managed_go2rtc):
        with temp_home(CAMERA_ENV) as home:
            spaced_home = home / "John Smith"  # A Windows profile folder with a space.
            clip = spaced_home / "sounds" / "hello.wav"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"RIFF")
            running = object() if managed_go2rtc else None
            with (
                patch.dict(os.environ, {paths.HOME_ENV: str(spaced_home)}),
                patch("opticnerve.go2rtc_manager.running_record", return_value=running),
                patch("opticnerve.speaker.requests.post") as post,
            ):
                post.return_value.status_code = 200
                post.return_value.json.return_value = {}
                send_audio_go2rtc(Config.load(), str(clip), None)
            return post

    def test_paths_with_spaces_are_relative_to_the_managed_go2rtc(self):
        # go2rtc refuses sources with spaces; 'go2rtc start' runs it inside <home>/runtime.
        post = self.play_spaced_clip(managed_go2rtc=True)
        src = post.call_args.kwargs["params"]["src"]
        self.assertEqual(src, f"ffmpeg:{Path('..') / 'sounds' / 'hello.wav'}#audio=pcma#input=file")

    def test_paths_with_spaces_need_the_managed_go2rtc(self):
        with self.assertRaisesRegex(ConfigError, "contains spaces.*go2rtc start"):
            self.play_spaced_clip(managed_go2rtc=False)

    def test_paths_without_spaces_stay_absolute(self):
        with temp_home(CAMERA_ENV) as home:
            clip = home / "hello.wav"
            clip.write_bytes(b"RIFF")
            with patch("opticnerve.speaker.requests.post") as post:
                post.return_value.status_code = 200
                post.return_value.json.return_value = {}
                send_audio_go2rtc(Config.load(), str(clip), None)
        self.assertEqual(post.call_args.kwargs["params"]["src"], f"ffmpeg:{clip.resolve()}#audio=pcma#input=file")

    def test_a_process_that_waits_for_playback_returns_once_the_clip_played(self):
        from opticnerve import speaker

        with temp_home(CAMERA_ENV) as home:
            clip = home / "hello.wav"
            clip.write_bytes(b"RIFF")
            with (
                patch("opticnerve.speaker.requests.post") as post,
                patch.object(speaker, "_wait_for_playback", True),
                patch.object(speaker, "audio_duration_seconds", return_value=1.5),
                patch.object(speaker.time, "sleep") as sleep,
            ):
                post.return_value.status_code = 200
                post.return_value.json.return_value = {}
                send_audio_go2rtc(Config.load(), str(clip), None)
                sleep.assert_called_once_with(1.5 + speaker.SPEAKER_MARGIN_SECONDS)
                # A clip whose length cannot be told fails before it plays.
                post.reset_mock()
                with patch.object(speaker, "audio_duration_seconds", side_effect=RuntimeError("Could not read")):
                    with self.assertRaisesRegex(RuntimeError, "Could not read"):
                        send_audio_go2rtc(Config.load(), str(clip), None)
                post.assert_not_called()

    def test_pacer_holds_the_next_clip_until_the_previous_one_ended(self):
        pacer = SpeakerPacer(margin_seconds=0.05)
        started = time.monotonic()
        pacer.wait()
        self.assertLess(time.monotonic() - started, 0.05)
        pacer.playing(0.2)
        self.assertGreater(pacer.remaining(), 0.2)
        started = time.monotonic()
        pacer.wait()
        self.assertGreaterEqual(time.monotonic() - started, 0.2)
        self.assertEqual(pacer.remaining(), 0.0)


class MediaSourceTests(unittest.TestCase):
    def test_cli_file_paths_resolve_against_cwd(self):
        with temp_home():
            source = parse_media_source("file:clip.mp4", "video")
            self.assertEqual(Path(source.value), Path.cwd() / "clip.mp4")

    def test_profile_file_paths_resolve_against_home(self):
        with temp_home() as home:
            (home / "sources.json").write_text(
                json.dumps({"replay": {"media": "video", "source": "file:replays/office.mp4"}}), encoding="utf-8"
            )
            source = parse_media_source("profile:replay", "video")
            self.assertEqual(Path(source.value), home / "replays" / "office.mp4")


def go2rtc_config_text(mode: str, tapo_auth=None) -> str:
    return write_go2rtc_config(Config.load(), mode, tapo_auth).path.read_text(encoding="utf-8")


class Go2rtcConfigTests(unittest.TestCase):
    def test_the_file_names_its_passwords_and_the_environment_carries_them(self):
        env = {**CAMERA_ENV, "OPTICNERVE_CAMERA_PASSWORD": "cam pass/1", "OPTICNERVE_CLOUD_PASSWORD": "test@camera&mic"}
        with temp_home(env):
            setup = write_go2rtc_config(Config.load(), "hybrid")
            text = setup.path.read_text(encoding="utf-8")
            api_password = go2rtc_api_password_path().read_text(encoding="ascii")
        self.assertIn('    - "rtsp://camera-user:${OPTICNERVE_RELAY_CAMERA_PASSWORD_1}@192.0.2.10:554/stream1"\n', text)
        self.assertIn('    - "rtsp://camera-user:${OPTICNERVE_RELAY_CAMERA_PASSWORD_1}@192.0.2.10:554/stream2"\n', text)
        self.assertIn('    - "tapo://${OPTICNERVE_RELAY_CLOUD_SECRET_1}@192.0.2.10"\n', text)
        self.assertEqual(
            setup.environment,
            {
                "OPTICNERVE_RELAY_CAMERA_PASSWORD_1": "cam%20pass%2F1",
                "OPTICNERVE_RELAY_CLOUD_SECRET_1": "test%40camera%26mic",
                "OPTICNERVE_RELAY_API_PASSWORD": api_password,
            },
        )
        for value in ("cam pass/1", "test@camera&mic", *setup.environment.values()):
            self.assertNotIn(value, text)

    def test_rtsp_mode_needs_no_cloud_password(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": "cloud-pass"}):
            setup = write_go2rtc_config(Config.load(), "rtsp")
            self.assertNotIn("OPTICNERVE_RELAY_CLOUD_SECRET_1", setup.environment)
            self.assertNotIn("tapo://", setup.path.read_text(encoding="utf-8"))

    def test_raw_auth_preserves_safe_passwords_and_rejects_ones_that_need_encoding(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": "test+camera!"}):
            setup = write_go2rtc_config(Config.load(), "tapo", "raw")
            self.assertEqual(setup.environment["OPTICNERVE_RELAY_CLOUD_SECRET_1"], "test+camera!")
        for password in ("test@camera", "test/camera", "test&camera", "test camera", "café"):
            with self.subTest(password=password), temp_home({**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": password}):
                with self.assertRaisesRegex(ConfigError, "OPTICNERVE_GO2RTC_TAPO_AUTH=plain") as caught:
                    write_go2rtc_config(Config.load(), "tapo", "raw")
                self.assertNotIn(password, str(caught.exception))
                self.assertFalse(go2rtc_config_path().exists())

    def test_the_other_auth_modes_carry_the_user_or_a_hash(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": "cloud pass", "OPTICNERVE_CLOUD_USER": "me@example.com"}):
            account = write_go2rtc_config(Config.load(), "tapo", "account")
            self.assertIn(
                '"tapo://me%40example.com:${OPTICNERVE_RELAY_CLOUD_SECRET_1}@192.0.2.10"', account.path.read_text("utf-8")
            )
            self.assertEqual(account.environment["OPTICNERVE_RELAY_CLOUD_SECRET_1"], "cloud%20pass")
            hashed = write_go2rtc_config(Config.load(), "tapo", "sha256")
            self.assertIn('"tapo://admin:${OPTICNERVE_RELAY_CLOUD_SECRET_1}@192.0.2.10"', hashed.path.read_text("utf-8"))
            self.assertRegex(hashed.environment["OPTICNERVE_RELAY_CLOUD_SECRET_1"], r"^[0-9A-F]{64}$")

    def test_a_hand_written_tapo_source_travels_whole_in_the_environment(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_TAPO_URL": "tapo://admin:ABCDEF@192.0.2.10"}):
            setup = write_go2rtc_config(Config.load(), "tapo")
            self.assertIn('    - "${OPTICNERVE_RELAY_TAPO_URL_1}"\n', setup.path.read_text(encoding="utf-8"))
            self.assertEqual(setup.environment["OPTICNERVE_RELAY_TAPO_URL_1"], "tapo://admin:ABCDEF@192.0.2.10")
        with temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_TAPO_URL": 'tapo://admin:AB"CD@192.0.2.10'}):
            with self.assertRaisesRegex(ConfigError, "cannot contain quotes") as caught:
                write_go2rtc_config(Config.load(), "tapo")
            self.assertNotIn("AB", str(caught.exception))

    def test_one_go2rtc_serves_every_camera_of_the_home(self):
        env = {**CAMERA_ENV, "OPTICNERVE_GO2RTC_STREAM": "living", "OPTICNERVE_GO2RTC_TAPO_URL": "tapo://admin:ABCDEF@192.0.2.10"}
        with temp_home(env) as home:
            (home / "away.txt").write_text("away pass\n", encoding="utf-8")
            (home / "cameras.json").write_text(
                json.dumps(
                    {
                        "away": {"host": "cam.example.net", "user": "u", "password_file": "away.txt", "rtsp_port": 41823},
                        "office": {"host": "192.0.2.11", "user": "v", "password_file": "away.txt", "go2rtc_stream": "desk"},
                    }
                ),
                encoding="utf-8",
            )
            # Any camera of the home may start it: the file is the same.
            setup = write_go2rtc_config(Config.load("office"), "auto")
            text = setup.path.read_text(encoding="utf-8")
        streams = text.split("streams:\n", 1)[1]
        self.assertEqual(
            streams,
            '  living:\n    - "${OPTICNERVE_RELAY_TAPO_URL_1}"\n'
            '  living_sub:\n    - "rtsp://camera-user:${OPTICNERVE_RELAY_CAMERA_PASSWORD_1}@192.0.2.10:554/stream2"\n'
            "  living_voice:\n"
            '  away:\n    - "rtsp://u:${OPTICNERVE_RELAY_CAMERA_PASSWORD_2}@cam.example.net:41823/stream1"\n'
            '  away_sub:\n    - "rtsp://u:${OPTICNERVE_RELAY_CAMERA_PASSWORD_2}@cam.example.net:41823/stream2"\n'
            "  away_voice:\n"
            '  desk:\n    - "rtsp://v:${OPTICNERVE_RELAY_CAMERA_PASSWORD_3}@192.0.2.11:554/stream1"\n'
            '  desk_sub:\n    - "rtsp://v:${OPTICNERVE_RELAY_CAMERA_PASSWORD_3}@192.0.2.11:554/stream2"\n'
            "  desk_voice:\n",
            "a profile neither inherits the .env camera's stream nor its hand-written tapo:// source",
        )
        self.assertEqual(setup.environment["OPTICNERVE_RELAY_CAMERA_PASSWORD_2"], "away%20pass")
        self.assertEqual(setup.environment["OPTICNERVE_RELAY_TAPO_URL_1"], "tapo://admin:ABCDEF@192.0.2.10")

    def test_cameras_that_would_share_a_stream_are_refused(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_STREAM": "office"}) as home:
            (home / "cameras.json").write_text(json.dumps({"office": {"host": "192.0.2.11", "user": "v"}}), encoding="utf-8")
            with self.assertRaisesRegex(
                ConfigError, "the camera of the .env and camera profile 'office' both need the go2rtc stream 'office'"
            ):
                write_go2rtc_config(Config.load(), "rtsp")
            self.assertFalse(go2rtc_config_path().exists())

    def test_a_home_with_only_profiles_needs_no_env_camera(self):
        with temp_home({"OPTICNERVE_CAMERA_PASSWORD": "camera-pass"}) as home:
            (home / "cameras.json").write_text(json.dumps({"office": {"host": "192.0.2.11", "user": "v"}}), encoding="utf-8")
            text = go2rtc_config_text("rtsp")
            self.assertIn("  office:\n", text)
            self.assertNotIn("tapo_cam", text)
            (home / "cameras.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "No camera to serve"):
                go2rtc_config_text("rtsp")

    def test_binds_to_loopback_by_default(self):
        with temp_home(CAMERA_ENV):
            text = go2rtc_config_text("rtsp")
            self.assertIn('listen: "127.0.0.1:1984"', text)
            self.assertIn('listen: "127.0.0.1:8554"', text)
            self.assertIn("stream2", text)
            self.assertIn("  tapo_cam_voice:\n", text)

    def test_lan_binding_is_opt_in(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_LAN": "true"}):
            self.assertIn('listen: ":1984"', go2rtc_config_text("rtsp"))

    def test_the_api_asks_for_a_password_and_serves_only_what_the_bridge_and_the_viewer_use(self):
        with temp_home(CAMERA_ENV):
            text = go2rtc_config_text("rtsp")
        self.assertIn(
            'api:\n  listen: "127.0.0.1:1984"\n  username: "bridge"\n  password: "${OPTICNERVE_RELAY_API_PASSWORD}"\n'
            '  local_auth: true\n  allow_paths:\n    - "/"\n    - "/api"\n    - "/api/streams"\n'
            '    - "/api/ws"\nexec:\n  allow_paths:\n    - "ffmpeg"\nrtsp:\n',
            text,
        )
        self.assertNotIn("/api/config", text)

    def test_the_lan_config_keeps_the_restrictions(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_LAN": "true"}):
            text = go2rtc_config_text("rtsp")
        self.assertIn("  local_auth: true\n", text)
        self.assertIn('  allow_paths:\n    - "/"\n', text)
        self.assertIn('exec:\n  allow_paths:\n    - "ffmpeg"\n', text)

    def test_the_api_password_is_made_once_and_sent_only_to_the_go2rtc_on_this_machine(self):
        with temp_home(CAMERA_ENV):
            self.assertIsNone(go2rtc_auth(Config.load()))  # The bridge never started a go2rtc here.
            first = write_go2rtc_config(Config.load(), "rtsp").environment["OPTICNERVE_RELAY_API_PASSWORD"]
            again = write_go2rtc_config(Config.load(), "rtsp").environment["OPTICNERVE_RELAY_API_PASSWORD"]
            self.assertEqual(first, again)
            self.assertGreaterEqual(len(first), 40)
            self.assertEqual(go2rtc_auth(Config.load()), ("bridge", first))
            with patch.dict(os.environ, {"OPTICNERVE_GO2RTC_URL": "http://192.0.2.77:1984"}):
                self.assertIsNone(go2rtc_auth(Config.load()))
                with patch.dict(os.environ, {"OPTICNERVE_GO2RTC_LAN": "true"}):
                    # 'go2rtc start' serves the LAN at that address: it asks for the same password.
                    self.assertEqual(go2rtc_auth(Config.load()), ("bridge", first))

    def test_bridge_calls_send_the_api_password(self):
        with temp_home(CAMERA_ENV), patch("opticnerve.speaker.requests.get") as get:
            password = write_go2rtc_config(Config.load(), "rtsp").environment["OPTICNERVE_RELAY_API_PASSWORD"]
            get.return_value = MagicMock(status_code=200, json=lambda: {})
            go2rtc_status(Config.load())
            self.assertEqual(get.call_args.kwargs["auth"], ("bridge", password))
            get.return_value = MagicMock(status_code=401, text="")
            with self.assertRaisesRegex(RuntimeError, "asks for a password the bridge does not have"):
                go2rtc_status(Config.load())

    @unittest.skipUnless(os.name == "posix", "POSIX file modes")
    def test_the_config_and_the_api_password_are_private_even_over_a_readable_file(self):
        with temp_home(CAMERA_ENV):
            path = go2rtc_config_path()
            path.write_text("old", encoding="utf-8")
            path.chmod(0o644)
            write_go2rtc_config(Config.load(), "rtsp")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(go2rtc_api_password_path().stat().st_mode & 0o777, 0o600)
            self.assertEqual([item.name for item in path.parent.iterdir() if item.suffix == ".tmp"], [])


class FakePtz:
    def __init__(self):
        self.calls = []

    def create_type(self, name):
        return MagicMock(name=name)

    def ContinuousMove(self, request):
        self.calls.append("move")

    def Stop(self, request):
        self.calls.append("stop")


class CameraUnitsPtz:
    """A head that reports and takes positions in its own units (a C200: degrees), and is where it was sent."""

    def __init__(self):
        self.at = {"x": 0.0, "y": 0.0}

    def create_type(self, name):
        return SimpleNamespace()

    def AbsoluteMove(self, request):
        self.at = dict(request.Position["PanTilt"])

    def GetStatus(self, request):
        return {"Position": {"PanTilt": dict(self.at)}}

    def Stop(self, request):
        pass


class PositionSpaceTests(unittest.TestCase):
    """A C200 advertises its pan and tilt range in degrees; the bridge keeps speaking -1..1."""

    C200 = PositionSpace((-170.0, 170.0), (-32.0, 35.0))

    def test_the_camera_range_maps_both_ways(self):
        self.assertEqual(self.C200.to_camera(1.0, -1.0), (170.0, -32.0))
        self.assertEqual(self.C200.to_camera(0.0, 0.0), (0.0, 1.5))
        for pan, tilt in ((0.3, -0.45), (-1.0, 1.0)):
            back = self.C200.from_camera(*self.C200.to_camera(pan, tilt))
            self.assertAlmostEqual(back[0], pan)
            self.assertAlmostEqual(back[1], tilt)
        self.assertEqual(PositionSpace().to_camera(0.3, -0.45), (0.3, -0.45), "a C210 advertises -1..1 itself")

    def test_the_advertised_range_is_read_from_the_camera(self):
        uri = "http://www.onvif.org/ver10/tptz/PanTiltSpaces/PositionGenericSpace"
        space = SimpleNamespace(
            URI=uri, XRange=SimpleNamespace(Min=-170.0, Max=170.0), YRange=SimpleNamespace(Min=-32.0, Max=35.0)
        )
        ptz = MagicMock()
        ptz.GetConfigurationOptions.return_value = SimpleNamespace(Spaces=SimpleNamespace(AbsolutePanTiltPositionSpace=[space]))
        profile = SimpleNamespace(PTZConfiguration=SimpleNamespace(token="ptz-1", DefaultAbsolutePantTiltPositionSpace=uri))
        self.assertEqual(position_space(ptz, profile), self.C200)
        ptz.GetConfigurationOptions.assert_called_once_with({"ConfigurationToken": "ptz-1"})
        ptz.GetConfigurationOptions.return_value = SimpleNamespace(Spaces=SimpleNamespace(AbsolutePanTiltPositionSpace=[]))
        with self.assertRaisesRegex(RuntimeError, "no absolute pan/tilt position space"):
            position_space(ptz, profile)

    def test_a_session_sends_and_reads_positions_in_the_camera_units(self):
        with temp_home(CAMERA_ENV):
            session = PtzSession(Config.load())
        fake = CameraUnitsPtz()
        session._ptz, session._profile, session._space = fake, MagicMock(token="profile-1"), self.C200
        with patch("opticnerve.ptz.serialized", side_effect=lambda status: status):
            reached = session.look_at(0.5, -0.45, 1.0)
            self.assertEqual(fake.at, {"x": 85.0, "y": self.C200.to_camera(0.5, -0.45)[1]})
            self.assertAlmostEqual(reached[0], 0.5)
            self.assertAlmostEqual(reached[1], -0.45)
            fake.at = {"x": -170.0, "y": 35.0}
            self.assertEqual(session.position(), (-1.0, 1.0))


class OnvifAddressTests(unittest.TestCase):
    """A camera behind a router's port forward reports its LAN address; the bridge uses the configured one."""

    LAN = "http://192.168.2.24:2020/onvif/service"

    def test_a_reported_address_goes_to_the_configured_host_and_port(self):
        self.assertEqual(
            configured_service_address(self.LAN, "cam.example.net", 46271), "http://cam.example.net:46271/onvif/service"
        )
        self.assertEqual(
            configured_service_address("http://192.168.2.24:2020/event-1_2020?x=1", "192.168.2.24", 2020),
            "http://192.168.2.24:2020/event-1_2020?x=1",
            "a camera on the LAN keeps its address",
        )

    def test_the_library_reads_every_service_address_through_the_configured_host(self):
        from onvif.definition import SERVICES

        camera_class = onvif_camera_class()
        camera = camera_class.__new__(camera_class)  # no network: only the address lookup is exercised
        camera.host, camera.port = "cam.example.net", 46271
        camera.wsdl_dir = inspect.signature(require_onvif().__init__).parameters["wsdl_dir"].default
        camera.xaddrs = {SERVICES[name]["ns"]: self.LAN for name in ("ptz", "media", "events")}
        for name in ("ptz", "media", "events"):
            self.assertEqual(camera.get_definition(name)[0], "http://cam.example.net:46271/onvif/service", name)
        self.assertEqual(camera.get_definition("devicemgmt")[0], "http://cam.example.net:46271/onvif/device_service")


class PtzSessionTests(unittest.TestCase):
    def make_session(self):
        with temp_home(CAMERA_ENV):
            session = PtzSession(Config.load())
        fake = FakePtz()
        session._ptz = fake
        session._profile = MagicMock(token="profile-1")
        return session, fake

    def test_stop_is_sent_even_when_interrupted_during_the_move(self):
        session, fake = self.make_session()
        with patch("opticnerve.ptz.time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                session.move("left", 1.0, 0.5)
        self.assertEqual(fake.calls, ["move", "stop"])

    def test_a_failed_stop_never_quotes_the_camera_password(self):
        session, fake = self.make_session()
        password = session.config.camera_password
        self.assertTrue(password)

        def refused(request):
            raise OSError(f"401 for http://admin:{password}@camera/onvif")

        fake.Stop = refused
        with self.assertRaisesRegex(RuntimeError, "PTZ Stop failed") as raised:
            session.stop()
        self.assertNotIn(password, str(raised.exception))
        self.assertIsNone(raised.exception.__cause__, "--debug prints the cause too, which no mask covers")

    def test_a_second_ctrl_c_cannot_cut_the_stop_short(self):
        session, fake = self.make_session()
        sending = threading.Event()

        def slow_stop(request):
            sending.set()
            time.sleep(0.2)  # Ctrl-C arrives while the Stop request is still being sent
            fake.calls.append("stop")

        fake.Stop = slow_stop
        with ctrl_c_while_main_waits(sending.is_set) as pressed:
            with self.assertRaises(KeyboardInterrupt):
                session.move("left", 0.05, 0.5)
        self.assertEqual(len(pressed), 1)
        self.assertEqual(fake.calls, ["move", "stop"])

    def test_a_failed_stop_says_the_head_may_keep_moving(self):
        session, fake = self.make_session()
        fake.Stop = MagicMock(side_effect=ConnectionError("network down"))
        with self.assertRaisesRegex(RuntimeError, "may keep moving.*opticnerve stop"):
            session.move("left", 0.05, 0.5)

    def test_stop_from_another_thread_ends_the_move_and_cancels_the_gesture(self):
        session, fake = self.make_session()
        errors = []

        def gesture():
            try:
                # look-around: steps of 2.8 s, 5.6 s and 2.8 s.
                play_gesture(session.config, "look-around", False, session=session)
            except MoveInterrupted as exc:
                errors.append(exc)

        with temp_home(CAMERA_ENV):
            worker = threading.Thread(target=gesture)
            worker.start()
            deadline = time.monotonic() + 2.0
            while fake.calls != ["move"] and time.monotonic() < deadline:
                time.sleep(0.01)
            started = time.monotonic()
            session.stop()
            stop_seconds = time.monotonic() - started
            worker.join(2.0)
        self.assertFalse(worker.is_alive())
        self.assertLess(stop_seconds, 0.5)
        self.assertEqual(len(errors), 1)
        # stop() itself, then the Stop that ends the interrupted step; the remaining steps never move.
        self.assertEqual(fake.calls, ["move", "stop", "stop"])
        session.move("left", 0.05, 0.5)
        self.assertEqual(fake.calls[-2:], ["move", "stop"])

    def test_rejects_out_of_range_moves_before_touching_the_motor(self):
        session, fake = self.make_session()
        with self.assertRaises(ConfigError):
            session.move("left", -1.0, 0.5)
        with self.assertRaises(ConfigError):
            session.move("left", 1.0, 2.0)
        with self.assertRaises(ConfigError):
            session.move_velocity(1.5, 0.0, 1.0)
        self.assertEqual(fake.calls, [])

    def test_scan_and_patrol_check_their_whole_plan_before_the_first_move(self):
        # A later step over the 15 s cap used to fail with the head already at an edge.
        with (
            temp_home(CAMERA_ENV) as home,
            patch("opticnerve.ptz.PtzSession") as session_class,
            patch("opticnerve.ptz.snapshot", side_effect=AssertionError("no snapshot expected")),
        ):
            config = Config.load()
            with self.assertRaisesRegex(ConfigError, r"scan --seconds must be in \(0, 7.5\]"):
                make_scan(config, 8.0, 0.35, None)
            with self.assertRaisesRegex(ConfigError, "PTZ speed"):
                make_scan(config, 1.0, 2.0, None)
            for dry_run in (True, False):
                with self.assertRaisesRegex(ConfigError, "Each patrol step would move for 30 s"):
                    make_patrol_scan(config, "left-to-right", 5.0, 60.0, 3, 0.35, None, dry_run)
            with self.assertRaisesRegex(ConfigError, "PTZ speed"):
                make_patrol_scan(config, "left-to-right", 5.0, 14.0, 7, 0.0, None, True)
            session_class.assert_not_called()
            self.assertFalse((home / "captures").exists() and any((home / "captures").iterdir()))


class GestureTests(unittest.TestCase):
    def test_packaged_gestures_are_valid_and_return_home(self):
        with temp_home():
            gestures = load_gestures()
        self.assertGreaterEqual(len(gestures), 20)
        for name, spec in gestures.items():
            if name in NOT_NET_ZERO:
                continue
            pan, tilt = net_displacement(spec)
            self.assertLess(abs(pan), NET_ZERO_TOLERANCE, f"{name} drifts in pan by {pan}")
            self.assertLess(abs(tilt), NET_ZERO_TOLERANCE, f"{name} drifts in tilt by {tilt}")

    def test_sleep_and_wake_cancel_out(self):
        with temp_home():
            gestures = load_gestures()
        sleep_pan, sleep_tilt = net_displacement(gestures["fall-asleep"])
        wake_pan, wake_tilt = net_displacement(gestures["wake-up"])
        self.assertAlmostEqual(sleep_tilt + wake_tilt, 0.0, places=6)
        self.assertAlmostEqual(sleep_pan + wake_pan, 0.0, places=6)

    def test_user_gesture_file_overrides_packaged_entry(self):
        with temp_home() as home:
            (home / "gestures.json").write_text(
                json.dumps({"yes": {"description": "custom", "steps": [{"pan": 0.0, "tilt": 0.2, "seconds": 0.5}]}}),
                encoding="utf-8",
            )
            steps = resolve_gesture_steps("yes", 1.0)
        self.assertEqual(steps, [{"pan": 0.0, "tilt": 0.2, "seconds": 0.5, "pause": 0.0}])

    def test_invalid_user_gesture_fails_fast(self):
        with temp_home() as home:
            (home / "gestures.json").write_text(
                json.dumps({"wild": {"steps": [{"pan": 3.0, "tilt": 0.0, "seconds": 0.5}]}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ConfigError, "within"):
                load_gestures()

    def test_gesture_numbers_must_be_finite_and_pauses_bounded(self):
        # "Infinity" or a pause in milliseconds would hold the motion lock (nearly) forever.
        cases = [
            ({"pan": 0.1, "seconds": 0.5, "pause": json.loads("Infinity")}, "pause must be a finite number"),
            ({"pan": 0.1, "seconds": 0.5, "pause": 500}, r"pause must be in \[0, 10\] seconds"),
            ({"pan": 0.1, "seconds": 0.5, "pause": -1}, r"pause must be in \[0, 10\]"),
            ({"pan": 0.1, "seconds": 0.5, "pause": None}, "pause must be a number; got None"),
            ({"pan": "0.1", "seconds": 0.5}, "pan must be a number; got '0.1'"),
            ({"pan": True, "seconds": 0.5}, "pan must be a number; got True"),
            ({"pan": 0.1, "seconds": json.loads("NaN")}, "seconds must be a finite number"),
            ({"pan": 0.1, "seconds": 0.5, "pause": 10**400}, "pause must be a finite number"),
        ]
        for step, message in cases:
            with self.subTest(step=step), temp_home() as home:
                (home / "gestures.json").write_text(json.dumps({"wild": {"steps": [step]}}), encoding="utf-8")
                with self.assertRaisesRegex(ConfigError, f"Gesture 'wild' step 0: {message}"):
                    load_gestures()


class ExpressTests(unittest.TestCase):
    def test_an_emotion_with_a_missing_gesture_fails_before_any_sound(self):
        # Persona packs are shared, so an emotion can name a gesture this bridge does not have.
        broken = Emotion(name="happy", gesture="moonwalk", sound="chirp", description="")
        with (
            temp_home(CAMERA_ENV),
            patch("opticnerve.expressions.resolve_emotion", return_value=broken),
            patch("opticnerve.sounds.play_sound") as play_sound,
        ):
            for dry_run in (False, True):
                with self.assertRaisesRegex(ConfigError, "Unknown gesture: moonwalk"):
                    express(Config.load(), "happy", dry_run=dry_run)
        play_sound.assert_not_called()


class PersonaTests(unittest.TestCase):
    def test_all_packaged_personas_are_complete_and_consistent(self):
        with temp_home():
            gestures = load_gestures()
            personas = list_personas()
            self.assertEqual({item["name"] for item in personas}, {"kawaii", "buddy", "serious", "guardian"})
            reference_keys = None
            for item in personas:
                persona = load_persona(item["name"])
                self.assertEqual(set(item["languages"]), {"en", "es"})
                for language in ("en", "es"):
                    self.assertIn(persona.default_name, persona.prompt(language, ""))
                    keys = set(persona.phrases(language))
                    reference_keys = reference_keys or keys
                    self.assertEqual(keys, reference_keys, f"{persona.name}/{language} phrase keys differ")
                for emotion in persona.emotions.values():
                    self.assertIn(emotion.gesture, gestures, f"{persona.name}:{emotion.name}")

    def test_user_persona_folder_replaces_packaged_one(self):
        with temp_home() as home:
            folder = home / "personas" / "kawaii"
            folder.mkdir(parents=True)
            (folder / "persona.json").write_text(
                json.dumps({"default_name": "Bolita", "emotions": {"happy": {"gesture": "yes", "sound": "happy"}}}),
                encoding="utf-8",
            )
            persona = load_persona("kawaii")
            self.assertEqual(persona.default_name, "Bolita")
            self.assertEqual(paths.home() / "personas" / "kawaii", persona.folder)


if __name__ == "__main__":
    unittest.main()
