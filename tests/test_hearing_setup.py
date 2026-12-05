import sys
import unittest
from unittest.mock import Mock, patch

from opticnerve import local_whisper, paths
from opticnerve.config import Config
from opticnerve.doctor import check_stt, check_stt_health
from opticnerve.envfile import read_env_file
from opticnerve.local_whisper import WhisperProfile
from opticnerve.stt import stt_check, stt_transcribe

from .helpers import temp_home
from .test_setup import run_cli


class HearingSetupTests(unittest.TestCase):
    def test_hardware_recommendation_uses_free_memory(self):
        for gpu_mib, ram_gib, expected in (
            (4096, 8, ("large-v3-turbo", "cuda", "float16")),
            (3072, 8, ("small", "cpu", "int8")),
            (0, 2, ("base", "cpu", "int8")),
            (0, 1, ("tiny", "cpu", "int8")),
        ):
            memory = Mock()
            memory.virtual_memory.return_value.available = ram_gib * 1024**3
            engine = Mock()
            engine.get_supported_compute_types.return_value = {"int8", "float32"}
            with (
                self.subTest(expected=expected),
                patch.dict(sys.modules, psutil=memory, ctranslate2=engine),
                patch.object(local_whisper, "_gpu_memory", return_value=(gpu_mib, "GPU memory checked")),
            ):
                profile, _ = local_whisper.recommend_profile()
                self.assertEqual(profile, WhisperProfile(*expected))

    def test_local_choice_is_checked_and_reused_by_the_bridge(self):
        with temp_home({"OPTICNERVE_LANGUAGE": "es"}):
            profile = WhisperProfile("small", "cpu", "int8")
            with (
                patch("opticnerve.setup_wizard._ensure_hearing_software"),
                patch("opticnerve.setup_wizard.recommend_profile", return_value=(profile, "CPU available")),
                patch("opticnerve.setup_wizard.cached_model", return_value=False),
                patch("opticnerve.setup_wizard.prepare_model") as prepare,
                patch("opticnerve.stt.require_local_engine"),
                patch("opticnerve.stt.transcribe_local", return_value="A la izquierda.") as recognize,
            ):
                code, output, error = run_cli(["setup", "--hearing", "--non-interactive"], stdin_tty=False)
                self.assertEqual(code, 0, error)
                self.assertIn("486 MB", output)
                self.assertIn("CPU available", output)
                prepare.assert_called_once_with("small")
                sample = paths.data_file("hearing") / "check.es.wav"
                recognize.assert_called_once_with(profile, sample, "es")
                self.assertTrue(sample.is_file())
                config = Config.load()
                self.assertEqual(config.stt_backend, "local-whisper")
                self.assertEqual(config.whisper_profile, profile)
                self.assertEqual(stt_transcribe(config, config.stt_backend, sample, "es", None).text, "A la izquierda.")
                with patch("opticnerve.doctor._missing_modules", return_value=[]):
                    self.assertEqual(check_stt(config)["status"], "ok")

    def test_declining_the_model_does_not_download_or_change_current_hearing(self):
        with temp_home() as home:
            old = b"OPTICNERVE_STT_BACKEND=local-http\nOPTICNERVE_STT_URL=http://localhost:8000/v1/audio/transcriptions\n"
            (home / ".env").write_bytes(old)
            with (
                patch("builtins.input", side_effect=["local", "skip"]),
                patch("opticnerve.setup_wizard._ensure_hearing_software"),
                patch("opticnerve.setup_wizard.recommend_profile", return_value=(WhisperProfile("small", "cpu", "int8"), "CPU")),
                patch("opticnerve.setup_wizard.cached_model", return_value=False),
                patch("opticnerve.setup_wizard.prepare_model") as download,
            ):
                code, _, error = run_cli(["setup", "--hearing"])
            self.assertEqual(code, 0, error)
            download.assert_not_called()
            self.assertEqual((home / ".env").read_bytes(), old)

    def test_changed_device_and_model_must_recognize_the_sample_before_saving(self):
        with temp_home() as home:
            old = b"OPENAI_API_KEY=private-test-secret\nOPTICNERVE_STT_BACKEND=openai\n"
            (home / ".env").write_bytes(old)
            with (
                patch("builtins.input", side_effect=["local", "change", "cpu", "tiny", "use"]),
                patch("opticnerve.setup_wizard._ensure_hearing_software"),
                patch(
                    "opticnerve.setup_wizard.recommend_profile",
                    return_value=(WhisperProfile("large-v3-turbo", "cuda", "float16"), "GPU available"),
                ),
                patch("opticnerve.setup_wizard.cpu_compute_type", return_value="int8"),
                patch("opticnerve.setup_wizard.cached_model", return_value=True),
                patch("opticnerve.setup_wizard.prepare_model") as download,
                patch("opticnerve.setup_wizard.stt_transcribe_once", return_value="right private-test-secret") as recognize,
            ):
                code, output, error = run_cli(["setup", "--hearing"])
            self.assertEqual(code, 1)
            self.assertEqual(recognize.call_args.args[0].whisper_profile, WhisperProfile("tiny", "cpu", "int8"))
            self.assertIn("Transcript: right ***", output)
            self.assertNotIn("private-test-secret", output + error)
            self.assertIn("did not contain the direction", error)
            download.assert_not_called()
            self.assertEqual((home / ".env").read_bytes(), old)

    def test_custom_server_receives_its_model_and_the_packaged_sample(self):
        with (
            temp_home(),
            patch("builtins.input", side_effect=["server", "http://localhost:8080", "qwen-asr", "sample"]),
            patch("opticnerve.stt.requests.post") as post,
        ):
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"text": "Turn left."}
            code, _, error = run_cli(["setup", "--hearing"])
            self.assertEqual(code, 0, error)
            self.assertEqual(post.call_args.kwargs["data"]["model"], "qwen-asr")
            self.assertEqual(post.call_args.args[0], "http://localhost:8080/v1/audio/transcriptions")
            self.assertEqual(post.call_args.kwargs["files"]["file"][0], "check.en.wav")
            self.assertEqual(read_env_file(paths.env_file())["OPTICNERVE_STT_HTTP_MODEL"], "qwen-asr")

    def test_transcription_only_server_can_be_verified_without_a_health_route(self):
        with temp_home({"OPTICNERVE_STT_URL": "http://localhost:8080/v1/audio/transcriptions"}):
            config = Config.load()
            response = Mock(status_code=404, text="No health route")
            with (
                patch("requests.get", return_value=response),
                patch("opticnerve.stt.stt_local_http", return_value="Turn left."),
            ):
                self.assertEqual(check_stt_health(config)["status"], "skip")
                result = stt_check(config, None, None, str(paths.data_file("hearing") / "check.en.wav"), "en")
                self.assertFalse(result["health_ok"])
                self.assertEqual(result["text"], "Turn left.")

    def test_failed_cloud_test_keeps_settings_and_never_calls_a_fallback(self):
        with temp_home() as home:
            old = b"OPTICNERVE_STT_FALLBACK_ENABLED=true\nDEEPGRAM_API_KEY=existing-secret\n"
            (home / ".env").write_bytes(old)
            with (
                patch("builtins.input", side_effect=["cloud", "openai", "sample"]),
                patch("getpass.getpass", return_value="hidden-test-key"),
                patch("opticnerve.stt.stt_openai", side_effect=RuntimeError("rejected hidden-test-key")),
                patch("opticnerve.stt.stt_deepgram") as other,
            ):
                code, output, error = run_cli(["setup", "--hearing"])
            self.assertEqual(code, 1)
            self.assertNotIn("hidden-test-key", output + error)
            other.assert_not_called()
            self.assertEqual((home / ".env").read_bytes(), old)

    def test_cloud_connection_check_sends_no_audio(self):
        with (
            temp_home({"DEEPGRAM_API_KEY": "private-key"}),
            patch("builtins.input", side_effect=["cloud", "deepgram", ""]),
            patch("opticnerve.stt.requests.get", return_value=Mock(status_code=200)) as get,
            patch("opticnerve.stt.requests.post") as post,
        ):
            code, stdout, stderr = run_cli(["setup", "--hearing"])
            self.assertEqual(code, 0, stderr)
            self.assertNotIn("private-key", stdout + stderr)
            get.assert_called_once_with(
                "https://api.deepgram.com/v1/auth/token",
                headers={"Authorization": "Token private-key"},
                timeout=10,
                allow_redirects=False,
            )
            post.assert_not_called()
            self.assertEqual(read_env_file(paths.env_file()), {"OPTICNERVE_STT_BACKEND": "deepgram"})
