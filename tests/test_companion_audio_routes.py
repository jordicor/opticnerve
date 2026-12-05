import copy
import unittest
from unittest.mock import Mock, patch

from opticnerve.companion.audio import PhoneSpeaker
from opticnerve.companion.audio_routes import RoutedSpeech, audio_state
from opticnerve.companion.remote import RemoteCamera
from opticnerve.companion.tools import CompanionTools
from opticnerve.config import Config
from opticnerve.errors import ConfigError

from .helpers import phone_audio_state, temp_home


class AudioRouteTests(unittest.TestCase):
    def test_status_requires_the_actual_endpoint_to_be_available(self):
        state = phone_audio_state()
        self.assertEqual(audio_state(state), state)
        invalid = copy.deepcopy(state)
        invalid["output"]["key"] = "output-1111111111111111"
        invalid["outputs"] = state["outputs"]
        with self.assertRaisesRegex(RuntimeError, "missing or ambiguous"):
            audio_state(invalid)

    def test_a_delayed_status_does_not_overwrite_a_manual_change(self):
        camera = Mock(routes_voice=True)
        tools = CompanionTools(camera, "Pocket")
        old, new = phone_audio_state(), phone_audio_state(observed_ns=2)
        new["output"] = new["outputs"][1]
        tools.observe_audio(new)
        camera.voice_status.return_value = old
        self.assertEqual(tools.run("voice_status", {}).result["output"], new["output"])

    def test_a_previous_phrase_cannot_clear_the_new_phrases_cancellation_marker(self):
        speaker = PhoneSpeaker(16000)
        first = speaker.pending_phrase()
        first.__enter__()
        speaker.clear()
        with speaker.pending_phrase():
            first.__exit__(None, None, None)
            self.assertTrue(speaker.phrase_active())
        self.assertFalse(speaker.phrase_active())

    def test_a_pending_phrase_can_be_interrupted_without_blocking_normal_drain(self):
        speaker = PhoneSpeaker(16000)
        with speaker.pending_phrase() as epoch:
            self.assertTrue(speaker.speaking())
            self.assertTrue(speaker.flush(timeout=0))
            speaker.clear()
            self.assertNotEqual(speaker.epoch(), epoch)
            self.assertFalse(speaker.phrase_active())

    def test_routed_speech_checks_restoration_and_session(self):
        camera = RemoteCamera(None, can_record=False, can_track=False, can_settings=False)
        state = phone_audio_state()
        output = state["outputs"][1]
        good = {"spoken": True, "default_restored": True, "output": output, "audio": state}
        with patch.object(camera, "_call", return_value=good):
            self.assertTrue(camera.say_voice(output["key"], b"\0\0", state["session"], 0)["spoken"])
        for change in ({"default_restored": False}, {"audio": {**state, "epoch": 1}}):
            with patch.object(camera, "_call", return_value={**good, **change}), self.assertRaises(RuntimeError):
                camera.say_voice(output["key"], b"\0\0", state["session"], 0)

    def test_cancellation_during_tts_never_replays_the_old_phrase(self):
        with temp_home():
            state = phone_audio_state()
            for close in (False, True):
                speaker = PhoneSpeaker(16000)
                camera = Mock()
                camera.voice_status.return_value = state
                speech = RoutedSpeech(Config.load(), camera, speaker, "test-voice")

                def generate(*args):
                    self.assertTrue(speaker.phrase_active())
                    self.assertTrue(speaker.speaking())
                    speech.close() if close else speaker.clear()
                    return b"\0\0" * 160

                with patch("opticnerve.companion.audio_routes.fetch_elevenlabs_speech", side_effect=generate):
                    with self.assertRaisesRegex(ConfigError, "canceled"):
                        speech.say("A private phrase.", state["outputs"][1]["key"], "en")
                camera.say_voice.assert_not_called()
                self.assertFalse(speaker.phrase_active())

    def test_phrase_uses_pcm_in_memory_and_preserves_the_default_output(self):
        with temp_home():
            state = phone_audio_state()
            speaker = PhoneSpeaker(16000)
            camera = Mock()
            camera.voice_status.return_value = state

            def play(output, pcm, session, epoch):
                self.assertTrue(speaker.phrase_active())
                self.assertTrue(speaker._routed)
                self.assertEqual(pcm, b"\0\0" * 160)
                self.assertEqual((session, epoch), (state["session"], 0))
                return {"spoken": True, "default_restored": True, "audio": state}

            camera.say_voice.side_effect = play
            speech = RoutedSpeech(Config.load(), camera, speaker, "test-voice")
            with patch("opticnerve.companion.audio_routes.fetch_elevenlabs_speech", return_value=b"\0\0" * 160) as synth:
                self.assertTrue(speech.say("Hello.", state["outputs"][1]["key"], "en")["spoken"])
            self.assertEqual(synth.call_args.args[0].elevenlabs_output_format, "pcm_16000")
            self.assertFalse(speaker.phrase_active())
            self.assertFalse(speaker._routed)

    def test_routed_phrase_selects_its_language_and_rejects_missing_voice_before_tts(self):
        with temp_home():
            state = phone_audio_state()
            camera = RemoteCamera(None, can_record=False, can_track=False, can_settings=False)
            speaker = PhoneSpeaker(16000)
            speech = RoutedSpeech(Config.load(), camera, speaker, "", voice_ids={"en": "A" * 20, "es": "B" * 20})
            tools = CompanionTools(camera, "Pocket", routed_speech=speech, audio_routes=state)
            args = {"text": "Hola.", "output": state["outputs"][1]["key"], "language": "es"}
            result = {"spoken": True, "default_restored": True, "audio": state}
            with (
                patch.object(camera, "voice_status", return_value=state),
                patch.object(camera, "say_voice", return_value=result),
                patch("opticnerve.companion.audio_routes.fetch_elevenlabs_speech", return_value=b"\0\0" * 160) as synth,
            ):
                self.assertTrue(tools.run("voice_say", args).result["spoken"])
                self.assertEqual(synth.call_args.args[2], "B" * 20)
                synth.reset_mock()
                with self.assertRaisesRegex(ConfigError, "ELEVENLABS_VOICE_ID_JA"):
                    tools.run("voice_say", {**args, "language": "ja"})
                synth.assert_not_called()
            fixed = CompanionTools(camera, "Pocket", routed_speech=RoutedSpeech(Config.load(), camera, speaker, "C" * 20))
            dynamic_schema = next(tool.parameters for tool in tools.catalog([]) if tool.name == "voice_say")
            fixed_schema = next(tool.parameters for tool in fixed.catalog([]) if tool.name == "voice_say")
            self.assertEqual(dynamic_schema, fixed_schema)
