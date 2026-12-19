import asyncio
import queue
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from opticnerve.body import RecordingBody
from opticnerve.companion.acoustics import AudioCheck, analyze_pcm, input_signature
from opticnerve.companion.audio import PhoneMicrophone
from opticnerve.companion.tools import CompanionTools
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.realtime.elevenlabs import client_tool
from opticnerve.realtime.session import RealtimeSession

from .helpers import AsyncTestCase, temp_home
from .test_companion import Camera
from .test_realtime import FakeMic, FakeOut, FakeProvider

RATE = 16000
INPUT = {
    "kind": "phone",
    "device_id": 3,
    "generation": 1,
    "sample_rate_hz": RATE,
    "device_sample_rate_hz": 48000,
    "source": "voice_communication",
    "echo_cancellation_enabled": True,
    "effective_source": "voice_communication",
    "client_effects": ["aec"],
    "device_effects": [],
}


def tone(amplitude=0.1, frequency=1000, seconds=1):
    samples = amplitude * np.sin(2 * np.pi * frequency * np.arange(int(RATE * seconds)) / RATE)
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()


CHUNK_01 = tone(seconds=0.1)


class MeasurementsTests(unittest.TestCase):
    def test_known_tone_levels_and_frequency_band(self):
        result = analyze_pcm(tone(), RATE)
        self.assertAlmostEqual(result["rms_dbfs"], -23.0, delta=0.1)
        self.assertAlmostEqual(result["sample_peak_dbfs"], -20.0, delta=0.1)
        self.assertEqual(result["full_scale_sample_percent"], 0)
        self.assertGreater(result["bands"][2]["energy_percent"], 99)
        self.assertAlmostEqual(result["strongest_frequency_hz"], 1000, delta=4)
        self.assertEqual(result["bursts_above_p10_plus_10_db"], 0)

    def test_rumble_clipping_and_repeated_bursts_are_distinct_measurements(self):
        rumble = analyze_pcm(tone(frequency=60), RATE)
        self.assertGreater(rumble["bands"][0]["energy_percent"], 99)
        self.assertAlmostEqual(rumble["strongest_frequency_hz"], 60, delta=4)
        clipped = analyze_pcm(tone(amplitude=2), RATE)
        self.assertEqual(clipped["sample_peak_dbfs"], 0)
        self.assertGreater(clipped["full_scale_sample_percent"], 40)
        chunks = [tone(amplitude=0.1 if i in {5, 6, 12, 18} else 0.005, seconds=0.1) for i in range(30)]
        bursts = analyze_pcm(b"".join(chunks), RATE)
        self.assertEqual(bursts["bursts_above_p10_plus_10_db"], 3)
        self.assertAlmostEqual(bursts["time_above_p10_plus_10_db_percent"], 4 / 30 * 100, delta=0.1)

    def test_invalid_or_silent_input_is_not_a_quiet_room_result(self):
        for pcm, rate in ((bytes(RATE * 2), RATE), (b"\x00\x20" * RATE, RATE), (b"x", RATE), (tone(), True), (tone(), 0)):
            with self.subTest(rate=rate, length=len(pcm)), self.assertRaises(ConfigError):
                analyze_pcm(pcm, rate)
        for value in ({}, {"input": {**INPUT, "generation": True}}, {"input": {**INPUT, "source": "unprocessed"}}):
            with self.assertRaises(ConfigError):
                input_signature(value)

    def test_partly_gated_audio_marks_censored_quiet_levels(self):
        result = analyze_pcm(bytes(RATE) + tone(seconds=0.5), RATE)
        self.assertEqual(result["constant_window_percent"], 50)
        self.assertTrue(result["quiet_percentile_at_measurement_floor"])


class ChecksTests(unittest.TestCase):
    def make(self, status=None):
        mic = Mock(sample_rate=RATE)
        mic.subscribe.return_value.get.side_effect = lambda timeout: (time.monotonic(), CHUNK_01, 0.07)
        out = FakeOut()
        check = AudioCheck(mic, out, status or Mock(return_value={"input": dict(INPUT)}), Mock())
        check._closed.wait = lambda timeout=None: check._closed.is_set()
        return check, mic, out

    def test_ambient_and_speech_keep_only_metrics_and_do_not_claim_snr(self):
        check, mic, _ = self.make()
        ambient = check.run({"microphone": "conversation", "phase": "ambient"})
        speech = check.run({"microphone": "conversation", "phase": "speech"})
        self.assertEqual(ambient["metrics"]["duration_seconds"], 30)
        self.assertEqual(speech["metrics"]["duration_seconds"], 10)
        self.assertEqual(speech["recorded_level_difference_db"], 0)
        self.assertFalse(speech["calibrated_spl"])
        self.assertNotIn("snr_db", speech)
        self.assertNotIn("pcm", speech)
        self.assertEqual(mic.unsubscribe.call_count, 2)
        self.assertFalse(check.discards(time.monotonic() + 1))
        check.close()
        with self.assertRaisesRegex(ConfigError, "canceled"):
            check.run({"microphone": "conversation", "phase": "ambient"})

    def test_a_route_change_invalidates_the_reference_and_the_running_sample(self):
        status = Mock(return_value={"input": dict(INPUT)})
        check, _, _ = self.make(status)
        check.run({"microphone": "conversation", "phase": "ambient"})
        status.return_value = {"input": {**INPUT, "generation": 2}}
        with self.assertRaisesRegex(ConfigError, "background first"):
            check.run({"microphone": "conversation", "phase": "speech"})
        status.side_effect = [{"input": dict(INPUT)}, {"input": {**INPUT, "generation": 3}}]
        with self.assertRaisesRegex(ConfigError, "changed during"):
            check.run({"microphone": "conversation", "phase": "ambient"})
        self.assertIsNone(check._baseline)

    def test_speaker_contamination_aborts_and_unsubscribes(self):
        check, mic, out = self.make()
        chunks = 0

        def contaminated(timeout):
            nonlocal chunks
            chunks += 1
            out.speaking_flag = chunks == 300  # Playback starts in the very last 100 ms packet.
            return time.monotonic(), CHUNK_01, 0.07

        mic.subscribe.return_value.get.side_effect = contaminated
        with self.assertRaisesRegex(ConfigError, "contaminated"):
            check.run({"microphone": "conversation", "phase": "ambient"})
        mic.unsubscribe.assert_called_once()
        self.assertFalse(check._active.is_set())

    def test_final_input_barrier_cannot_overflow_the_finished_diagnostic_subscription(self):
        mic = PhoneMicrophone(RATE)
        subscribe = mic.subscribe
        chunk = tone(seconds=0.02)

        def streamed(maxsize):
            subscription = subscribe(maxsize)
            get = subscription.get

            def next_chunk(timeout):
                mic.feed(chunk)
                return get(timeout=timeout)

            subscription.get = next_chunk
            return subscription

        mic.subscribe = streamed
        barriers = 0

        def barrier():
            nonlocal barriers
            barriers += 1
            if barriers == 2:
                # More than the diagnostic queue could hold arrives while its final RPC is pending.
                for _ in range(201):
                    mic.feed(chunk)
            return {"input": dict(INPUT)}

        check = AudioCheck(mic, FakeOut(), barrier, Mock())
        check._closed.wait = lambda timeout=None: check._closed.is_set()
        result = check.run({"microphone": "conversation", "phase": "ambient"})
        self.assertEqual(result["metrics"]["duration_seconds"], 30)
        self.assertGreater(mic.level(), 0)
        check.close()
        mic.close()

    def test_cancel_wakes_a_check_and_rejects_another_while_running(self):
        check, mic, _ = self.make()
        waiting = threading.Event()
        errors = []

        def empty(timeout):
            waiting.set()
            time.sleep(0.01)
            raise queue.Empty

        mic.subscribe.return_value.get.side_effect = empty

        def run():
            try:
                check.run({"microphone": "conversation", "phase": "ambient"})
            except ConfigError as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=run)
        worker.start()
        try:
            self.assertTrue(waiting.wait(2))
            self.assertTrue(check.discards(time.monotonic()))
            with self.assertRaisesRegex(ConfigError, "already running"):
                check.run({"microphone": "conversation", "phase": "ambient"})
        finally:
            check.close()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIn("canceled", errors[0])
        mic.unsubscribe.assert_called_once()

    def test_tool_is_only_offered_with_an_audio_path_and_has_time_for_the_sample(self):
        self.assertNotIn("audio_check", {spec.name for spec in CompanionTools(Camera(), "Mochi").catalog([])})
        check, _, _ = self.make()
        companion = CompanionTools(Camera(), "Mochi", audio_check=check)
        spec = next(spec for spec in companion.catalog([]) if spec.name == "audio_check")
        offered = client_tool(spec)
        self.assertGreater(offered["response_timeout_secs"], 60)
        self.assertEqual(offered["execution_mode"], "post_tool_speech")
        with self.assertRaises(ConfigError):
            companion.run("audio_check", {"phase": "ambient", "seconds": 10})

    def test_phone_measurement_restores_voice_and_compares_new_recorder_instances(self):
        check, _, _ = self.make()
        state = {"input": dict(INPUT)}
        generation = 0

        def select(enabled):
            nonlocal generation
            generation += 1
            state["input"] = (
                {**INPUT, "source": "voice_recognition", "generation": generation, "echo_cancellation_enabled": False}
                if enabled
                else dict(INPUT)
            )

        check.select_input = Mock(side_effect=select)
        check.input_barrier = lambda: state
        ambient = check.run({"phase": "ambient"})
        speech = check.run({"phase": "speech"})
        self.assertEqual(ambient["input"]["source"], "voice_recognition")
        self.assertEqual(speech["recorded_level_difference_db"], 0)
        self.assertEqual(state["input"]["source"], "voice_communication")
        self.assertEqual([call.args[0] for call in check.select_input.call_args_list], [True, False, True, False])

    def test_failed_restoration_stops_voice_instead_of_sending_the_wrong_input(self):
        check, mic, _ = self.make()
        check.input_barrier = lambda: {"input": {**INPUT, "source": "voice_recognition", "echo_cancellation_enabled": False}}
        check.select_input = Mock(side_effect=[None, RuntimeError("Device disconnected")])
        with self.assertRaisesRegex(RuntimeError, "voice was stopped"):
            check.run({"phase": "ambient"})
        mic.fail.assert_called_once()
        failure = mic.fail.call_args.args[0]
        real_mic = PhoneMicrophone(RATE)
        real_mic.fail(failure)
        with self.assertRaisesRegex(RuntimeError, "Device disconnected"):
            real_mic.level()

    def test_cancel_dedicated_measurement_restores_conversation_input(self):
        check, mic, _ = self.make()
        state = {"input": dict(INPUT)}

        def select(enabled):
            state["input"] = (
                {**INPUT, "source": "voice_recognition", "echo_cancellation_enabled": False} if enabled else dict(INPUT)
            )

        check.select_input = Mock(side_effect=select)
        check.input_barrier = lambda: state

        def canceled(timeout):
            check.close()
            return time.monotonic(), CHUNK_01, 0.07

        mic.subscribe.return_value.get.side_effect = canceled
        with self.assertRaisesRegex(ConfigError, "canceled"):
            check.run({"phase": "ambient"})
        self.assertEqual(state["input"]["source"], "voice_communication")
        self.assertEqual([call.args[0] for call in check.select_input.call_args_list], [True, False])

    def test_cancel_as_preamble_finishes_does_not_open_measurement_input(self):
        check, _, out = self.make()

        def finished():
            check.close()
            return False

        out.speaking = finished
        with self.assertRaisesRegex(ConfigError, "canceled"):
            check.run({"phase": "ambient"})
        check.select_input.assert_not_called()

    def test_missing_background_fails_before_opening_a_dedicated_microphone(self):
        check, mic, _ = self.make()
        ordinary_audio = time.monotonic()
        with self.assertRaisesRegex(ConfigError, "background first"):
            check.run({"phase": "speech"})
        check.select_input.assert_not_called()
        mic.subscribe.assert_not_called()
        self.assertFalse(check.discards(ordinary_audio))


class PrivacyTests(AsyncTestCase):
    async def test_check_audio_and_its_queued_tail_are_not_sent_to_the_voice_model(self):
        with temp_home():
            config = Config.load()
            provider, out = FakeProvider(), FakeOut()
            mic = FakeMic([], rate=provider.input_rate)
            check = AudioCheck(mic, out, lambda: {"input": INPUT}, Mock())
            companion = CompanionTools(Camera(), "Mochi", audio_check=check)
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config, time_scale=0),
                mic,
                out,
                companion=companion,
                gate="always",
                echo_cancelled=True,
            )
            session._provider_connected = True
            check._discard_until = time.monotonic()
            sample, subsequent = tone(seconds=0.1), tone(amplitude=0.2, seconds=0.1)
            session._chunks.put_nowait((check._discard_until - 0.1, sample, 0.07))
            session._chunks.put_nowait((check._discard_until + 0.1, subsequent, 0.14))
            session._chunks.put_nowait(None)
            try:
                await asyncio.wait_for(session._send_loop(), 2)
            finally:
                companion.close()
                session._motion_executor.shutdown(wait=False)
                session._io_executor.shutdown(wait=False)
            self.assertEqual(provider.audio, [subsequent])
