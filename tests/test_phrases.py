import json
import shutil
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from unittest.mock import Mock, patch

from opticnerve import paths
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.personas import NAME_RE, list_personas, load_persona
from opticnerve.pet.rules import load_rules
from opticnerve.phrases import load_phrase_index, load_phrases, phrase_audio, phrase_build, phrase_mp3_path
from opticnerve.voice import speech_cache_dir, tts_cached

from .helpers import temp_home

VOICE_ENV = {"ELEVENLABS_API_KEY": "test-key", "ELEVENLABS_VOICE_ID": "A" * 20, "OPTICNERVE_SPEECH": "voice"}
MP3 = b"ID3 a whole mp3"


def shared_pack(home, phrases):
    """A user copy of the kawaii pack with its English phrases replaced, like a downloaded pack."""
    folder = home / "personas" / "kawaii"
    shutil.copytree(paths.data_file("personas") / "kawaii", folder)
    (folder / "phrases.en.json").write_text(json.dumps(phrases), encoding="utf-8")


class PhraseNameTests(unittest.TestCase):
    def test_packaged_phrases_and_behavior_references_are_valid_names(self):
        with temp_home():
            for item in list_personas():
                for language in item["languages"]:
                    for name in load_persona(item["name"]).phrases(language):
                        self.assertRegex(name, NAME_RE)
            load_rules(Config.load())

    def test_a_shared_pack_cannot_name_files_outside_the_cache(self):
        for name in ("../../evil", "/etc/evil", "C:/evil", "why?", "star*", "Hello", "a b", ""):
            with self.subTest(name=name), temp_home(VOICE_ENV) as home:
                shared_pack(home, {"hello": "Hi!", name: "Gotcha"})
                with patch("opticnerve.voice.requests.post") as post:
                    with self.assertRaisesRegex(ConfigError, "Phrase names must be lowercase words joined by dashes"):
                        load_phrases(Config.load())
                    with self.assertRaises(ConfigError):
                        phrase_build(Config.load())
                post.assert_not_called()


class AtomicCacheTests(unittest.TestCase):
    def tts_response(self):
        return Mock(status_code=200, content=MP3)

    def test_concurrent_builds_keep_both_phrases_and_synthesize_each_once(self):
        with temp_home(VOICE_ENV) as home:
            shared_pack(home, {"hello": "Hi!", "bye": "Bye!"})
            config = Config.load()
            start = Barrier(3)

            def build(name):
                start.wait(timeout=5)
                return phrase_build(config, only=name)

            with (
                patch("opticnerve.voice.requests.post", return_value=self.tts_response()) as post,
                ThreadPoolExecutor(3) as pool,
            ):
                results = list(pool.map(build, ("hello", "bye", "hello")))
            self.assertEqual(sorted(name for result in results for name in result["built"]), ["bye", "hello"])
            self.assertEqual([name for result in results for name in result["skipped"]], ["hello"])
            self.assertEqual(post.call_count, 2)
            self.assertEqual(sorted(load_phrase_index(config)), ["bye", "hello"])

    def test_an_interrupted_tts_write_never_leaves_a_cache_entry(self):
        # tts_cached trusts any file it finds, so a cut-off write used to be replayed forever.
        with temp_home(VOICE_ENV):
            config = Config.load()
            with (
                patch("opticnerve.voice.requests.post", return_value=self.tts_response()),
                patch("opticnerve.files.os.replace", side_effect=KeyboardInterrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    tts_cached(config, "hello there", None)
            self.assertEqual(list(speech_cache_dir().iterdir()), [])
            with patch("opticnerve.voice.requests.post", return_value=self.tts_response()) as post:
                self.assertEqual(tts_cached(config, "hello there", None).read_bytes(), MP3)
                self.assertEqual(tts_cached(config, "hello there", None).read_bytes(), MP3)
            post.assert_called_once()

    def test_failed_voice_change_keeps_the_previous_recording_playable(self):
        with temp_home(VOICE_ENV):
            config = Config.load()
            with patch("opticnerve.voice.requests.post", return_value=self.tts_response()):
                phrase_build(config, only="hello")
            new_voice = replace(config, elevenlabs_voice_id="B" * 20)
            with patch("opticnerve.voice.requests.post", return_value=Mock(status_code=503, text="Unavailable")):
                with self.assertRaisesRegex(RuntimeError, "503"):
                    phrase_build(new_voice, only="hello")
            self.assertEqual(phrase_audio(config, "hello").read_bytes(), MP3)

    def test_phrase_build_writes_lines_and_index_in_one_step(self):
        with temp_home(VOICE_ENV) as home:
            shared_pack(home, {"hello": "Hi!", "bye": "Bye!"})
            config = Config.load()
            with (
                patch("opticnerve.voice.requests.post", return_value=self.tts_response()),
                patch("opticnerve.files.os.replace", side_effect=OSError("disk full")),
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    phrase_build(config)
            folder = phrase_mp3_path(config, "hello").parent
            self.assertEqual(list(folder.iterdir()) if folder.exists() else [], [])
            with patch("opticnerve.voice.requests.post", return_value=self.tts_response()):
                result = phrase_build(config)
            self.assertEqual(sorted(result["built"]), ["bye", "hello"])
            self.assertEqual(phrase_mp3_path(config, "hello").read_bytes(), MP3)
            self.assertEqual(sorted(load_phrase_index(config)), ["bye", "hello"])
            self.assertEqual(sorted(item.name for item in folder.iterdir()), ["bye.mp3", "hello.mp3", "index.json"])


if __name__ == "__main__":
    unittest.main()
