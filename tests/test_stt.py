import json
import unittest
from unittest.mock import patch

from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.stt import transcribe_file

from .helpers import temp_home


class TranscriptFileTests(unittest.TestCase):
    def test_fallback_records_the_provider_and_model_that_handled_the_audio(self):
        with temp_home({"OPTICNERVE_STT_FALLBACK_ENABLED": "true", "DEEPGRAM_API_KEY": "test-key"}) as home:
            audio = home / "sample.wav"
            audio.touch()
            config = Config.load()
            with (
                patch("opticnerve.stt.stt_local_http", side_effect=RuntimeError("Local server unavailable")),
                patch("opticnerve.stt.stt_deepgram", return_value="Hello"),
            ):
                output = transcribe_file(config, str(audio), None, "en", "local-http", "http://localhost", False, False)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                payload, {"backend": "deepgram", "model": config.deepgram_stt_model, "language": "en", "text": "Hello"}
            )
            self.assertEqual(output.with_suffix(".txt").read_text(encoding="utf-8"), "Hello\n")

    def test_text_output_cannot_overwrite_its_json_or_an_existing_text_file(self):
        with temp_home() as home:
            audio = home / "sample.wav"
            audio.touch()
            existing = home / "notes.txt"
            existing.write_text("Keep this", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "--out"):
                transcribe_file(Config.load(), str(audio), str(existing), None, "local-http", None, False, False)
            self.assertEqual(existing.read_text(encoding="utf-8"), "Keep this")
