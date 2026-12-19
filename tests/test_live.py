import argparse
import contextlib
import io
import queue
import subprocess
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional
from unittest.mock import patch

from opticnerve.cli import build_parser
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.live import ConversationLoop, SharedVoice, SilentReplies, live_rules
from opticnerve.media import mic_gain_args
from opticnerve.pet.rules import load_rules
from opticnerve.realtime import budget as usage
from opticnerve.speaker import volume_adjusted_clip

from .helpers import CAMERA_ENV, enroll_owner, frozen_datetime, here_now, temp_home

RATE = 8000


class FakeBus:
    sample_rate = RATE

    def __init__(self) -> None:
        self.playing = False
        self.starts = 0
        self.stops = 0
        self.written: List[bytes] = []
        self.mixed: List[bytes] = []
        self.cleared = 0
        self.speaking_flag = False
        self.stop_error: Optional[BaseException] = None

    def start_playback(self) -> None:
        if self.playing:
            raise AssertionError("already playing")
        self.playing = True
        self.starts += 1

    def stop_playback(self) -> None:
        if self.stop_error is not None:
            raise self.stop_error
        self.playing = False
        self.stops += 1

    def write(self, pcm: bytes) -> float:
        self.written.append(pcm)
        return time.monotonic()

    def mix(self, pcm: bytes) -> None:
        self.mixed.append(pcm)

    def clear(self) -> float:
        self.cleared += 1
        return 0.0

    def speaking(self) -> bool:
        return self.speaking_flag

    def flush(self, timeout: Optional[float] = None) -> bool:
        return True

    def check_playback(self) -> None:
        pass

    def recent_level(self, seconds: float) -> float:
        return 0.0

    def pending_seconds(self) -> float:
        return 0.0


def wait_for(condition: Callable[[], bool], timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class SharedVoiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = self.enterContext(temp_home())
        self.clip = self.home / "chirp.wav"
        self.clip.write_bytes(b"RIFF")
        self.decoded: List[str] = []
        self.now = [100.0]

    def decode(self, path: Any, rate: int) -> bytes:
        self.decoded.append(str(path))
        self.assertEqual(rate, RATE)
        return bytes(1600)  # 0.1 s at 8 kHz

    def voice(self, bus: FakeBus, detach_after: float = 5.0) -> SharedVoice:
        voice = SharedVoice(bus, detach_after=detach_after, poll_seconds=0.01, decode=self.decode, clock=lambda: self.now[0])
        self.addCleanup(voice.close)
        return voice

    def test_pet_sounds_attach_the_speaker_on_demand_and_decode_once(self):
        bus = FakeBus()
        voice = self.voice(bus)
        self.assertFalse(voice.attached)
        result = voice.play(self.clip)
        self.assertEqual(result["duration_seconds"], 0.1)
        self.assertEqual(bus.starts, 1)
        self.assertEqual(bus.written, [bytes(1600)])
        voice.play(self.clip)
        self.assertEqual(bus.starts, 1)  # still attached: no lead-in either
        self.assertEqual(len(bus.written), 2)
        self.assertEqual(self.decoded, [str(self.clip)])
        with self.assertRaisesRegex(RuntimeError, "does not exist"):
            voice.play(self.home / "missing.wav")

    def test_a_lower_voice_volume_scales_everything_it_plays_and_is_kept_for_next_time(self):
        from array import array

        from opticnerve.live import VoiceVolume

        loud = array("h", [10000, -10000] * 400).tobytes()
        volume = VoiceVolume(self.home / "voice-volume.json")
        self.assertEqual(volume.percent, 100, "no file yet: full volume")
        bus = FakeBus()
        voice = SharedVoice(bus, poll_seconds=0.01, decode=lambda path, rate: loud, volume=volume)
        self.addCleanup(voice.close)
        voice.write(loud)
        self.assertEqual(bus.written[-1], loud, "at 100 % nothing changes")
        self.assertEqual(volume.set(40), 40)
        voice.write(loud)
        voice.mix(loud)
        voice.play(self.clip)
        for played in (bus.written[-2], bus.mixed[-1], bus.written[-1]):
            self.assertEqual(array("h", played)[:2].tolist(), [4000, -4000])
        self.assertEqual(VoiceVolume(self.home / "voice-volume.json").percent, 40, "kept for the next run")
        for wrong in (0, 101, 50.5, True, "40"):
            with self.assertRaisesRegex(ConfigError, "whole percent from 5 to 100"):
                volume.set(wrong)
        self.assertEqual(volume.percent, 40)
        with patch("opticnerve.live.write_atomic", side_effect=PermissionError("Read-only volume file")):
            with self.assertRaises(PermissionError):
                volume.set(20)
        self.assertEqual(volume.percent, 40, "a failed write must not change the playing volume")
        self.assertEqual(VoiceVolume(self.home / "voice-volume.json").percent, 40)

    def test_the_speaker_detaches_after_silence_unless_a_conversation_holds_it(self):
        bus = FakeBus()
        voice = self.voice(bus)
        voice.play(self.clip)
        bus.speaking_flag = True
        self.now[0] += 60
        # Until the watcher saw that sound now: a loaded machine can leave it unscheduled for a while.
        self.assertTrue(wait_for(lambda: voice._last_active == self.now[0]))
        self.assertEqual(bus.stops, 0)  # still playing a sound
        bus.speaking_flag = False
        self.assertFalse(wait_for(lambda: bus.stops > 0, 0.1))  # silent, but only just
        self.now[0] += 6
        self.assertTrue(wait_for(lambda: bus.stops == 1))
        voice.start_playback()
        self.assertEqual(bus.starts, 2)
        self.now[0] += 60
        self.assertFalse(wait_for(lambda: bus.stops > 1, 0.1))  # a conversation holds it
        voice.release()
        self.now[0] += 6
        self.assertTrue(wait_for(lambda: bus.stops == 2))

    def test_attaching_for_the_first_reply_leaves_the_microphone_open(self):
        bus = FakeBus()
        voice = self.voice(bus)
        voice.start_playback()
        self.assertTrue(voice.attached)
        self.assertEqual(bus.written, [])
        self.assertFalse(voice.speaking())

    def test_a_late_ambient_clip_cannot_follow_the_name_acknowledgment(self):
        from concurrent.futures import ThreadPoolExecutor

        decoding, release = threading.Event(), threading.Event()

        def decode(path, rate):
            decoding.set()
            self.assertTrue(release.wait(3))
            return b"ambient"

        bus = FakeBus()
        voice = SharedVoice(bus, decode=decode)
        self.addCleanup(voice.close)
        with ThreadPoolExecutor(1) as pool:
            clip = pool.submit(voice.play, self.clip)
            try:
                self.assertTrue(decoding.wait(3))
                voice.start_playback()
                voice.mix(b"acknowledgment")
            finally:
                release.set()
            self.assertEqual(clip.result(timeout=3)["skipped"], "conversation")
        self.assertEqual(bus.written, [])
        self.assertEqual(bus.mixed, [b"acknowledgment"])
        voice.release()
        voice.play(self.clip)
        self.assertEqual(bus.written, [b"ambient"], "ambient playback resumes after the conversation")

    def test_a_failed_detach_fails_every_later_call(self):
        bus = FakeBus()
        bus.stop_error = RuntimeError("go2rtc is not reachable")
        voice = self.voice(bus, detach_after=1.0)
        voice.play(self.clip)
        self.now[0] += 5
        self.assertTrue(wait_for(lambda: voice._error is not None))
        with self.assertRaisesRegex(RuntimeError, "live voice failed: go2rtc is not reachable"):
            voice.speaking()
        with self.assertRaisesRegex(RuntimeError, "live voice failed"):
            voice.play(self.clip)

    def test_return_turn_sound_uses_the_conversation_output_and_respects_the_switch(self):
        from types import SimpleNamespace

        from opticnerve.commands.live import LiveCamera
        from opticnerve.realtime.tools import MoveSounds

        bus = FakeBus()
        voice = SharedVoice(bus, decode=lambda path, rate: b"\x10\x00" * 80)
        self.addCleanup(voice.close)
        camera = SimpleNamespace(config=Config.load(), voice=voice, move_sounds=MoveSounds())
        voice.start_playback()
        LiveCamera._turn_sound(camera)
        self.assertEqual(len(bus.mixed), 1, "the conversation owns the speaker but its return sound still plays")
        self.assertEqual(bus.written, [])
        camera.move_sounds.set(False)
        LiveCamera._turn_sound(camera)
        self.assertEqual(len(bus.mixed), 1)
        camera.move_sounds.set(True)
        bus.speaking_flag = True
        LiveCamera._turn_sound(camera)
        self.assertEqual(len(bus.mixed), 1, "nothing over the model's voice")


class FakeEngine:
    def __init__(self) -> None:
        self.calls: List[str] = []

    def pause(self, *, on_paused=None) -> None:
        self.calls.append("pause")
        if on_paused is not None:
            on_paused()

    def resume(self) -> None:
        self.calls.append("resume")

    def stop(self) -> None:
        self.calls.append("stop")


class ScriptedSession:
    def __init__(self, script: Callable[["ScriptedSession"], Awaitable[Dict[str, Any]]], *args: Any, **options: Any):
        self.script = script
        self.args = args
        self.options = options
        self.stop_requested = threading.Event()
        self.opened: List[str] = []
        self.audience: Any = None
        self.audiences: List[Any] = []
        self.conversation_id = ""

    def current_audience(self) -> Any:
        if not self.audiences or self.audiences[-1] != self.audience:
            self.audiences.append(self.audience)
        return self.audience

    def request_stop(self) -> None:
        self.stop_requested.set()

    def open_now(self, cue: str, household: str = "") -> bool:
        self.opened.append(cue + household)
        return True

    async def run(self) -> Dict[str, Any]:
        return await self.script(self)


async def talk_then_end_audio(session: ScriptedSession) -> Dict[str, Any]:
    session.options["prepare"](session.args[4].start_playback)
    return {"reason": "audio_ended", "connected": True, "seconds": 3.0}


async def wait_for_stop(session: ScriptedSession) -> Dict[str, Any]:
    while not session.stop_requested.is_set():
        await asyncio_sleep()
    return {"reason": "stopped", "connected": False}


async def fail_after_taking_the_body(session: ScriptedSession) -> Dict[str, Any]:
    session.options["prepare"](session.args[4].start_playback)
    raise RuntimeError("provider closed the socket")


async def asyncio_sleep() -> None:
    import asyncio

    await asyncio.sleep(0.01)


class ConversationLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = self.enterContext(temp_home({"OPTICNERVE_REALTIME_DAILY_MINUTES": "5"}))
        self.config = Config.load()
        self.engine = FakeEngine()
        self.bus = FakeBus()
        self.voice = SharedVoice(self.bus, poll_seconds=0.01, decode=lambda path, rate: b"")
        self.addCleanup(self.voice.close)
        self.records: List[Dict[str, Any]] = []
        self.providers = 0

    def make_provider(self) -> object:
        self.providers += 1
        return object()

    def loop(self, scripts: Iterator[Any], **options: Any) -> ConversationLoop:
        def factory(*args: Any, **kwargs: Any) -> ScriptedSession:
            return ScriptedSession(next(scripts), *args, **kwargs)

        options.setdefault("self_gate", lambda: None)
        return ConversationLoop(
            self.config,
            engine=self.engine,
            body=object(),
            voice=self.voice,
            mic=object(),
            make_provider=self.make_provider,
            session_options={"daily_budget_minutes": self.config.realtime_daily_minutes, "idle_timeout": 20.0},
            log=self.records.append,
            session_factory=factory,
            budget_poll_seconds=0.01,
            **options,
        )

    def types(self) -> List[str]:
        return [record["type"] for record in self.records]

    def test_a_conversation_pauses_the_pet_and_gives_the_body_back(self):
        loop = self.loop(iter([talk_then_end_audio]))
        loop.start()
        loop.join(5)
        self.assertEqual(self.engine.calls, ["pause", "resume", "stop"])
        self.assertEqual(loop.conversations, 1)
        self.assertEqual(self.providers, 1)
        self.assertEqual(self.types(), ["conversation_start", "conversation_end", "conversation"])
        self.assertEqual(self.bus.cleared, 1)  # a queued pet sound is dropped for the first words

    def test_a_post_they_asked_for_goes_to_the_mind_when_the_conversation_ends(self):
        posts: List[Any] = []
        for action, told in (
            ({"pan": -0.39, "tilt": -0.81, "stay": True}, [(-0.39, -0.81)]),
            ({"pan": 0.0, "tilt": 0.0}, [None]),
            (None, []),
        ):

            async def talk(session):
                if action is not None:
                    session.options["on_tool"]("look_at", action)
                return await talk_then_end_audio(session)

            posts.clear()
            self.records.clear()
            loop = self.loop(iter([talk]), post=posts.append)
            loop.start()
            loop.join(5)
            self.assertEqual(posts, told, "the post does not depend on a face detector")
        ends = [record for record in self.records if record["type"] == "conversation_end"]
        self.assertEqual(ends[-1]["post"], "unchanged")

    def test_the_lines_of_a_conversation_keep_whom_it_was_with_and_whether_it_may_learn(self):
        from opticnerve.memory import Audience
        from opticnerve.talk import TalkMemory

        owner = enroll_owner("Jordi")
        talk = TalkMemory(here_now, "home")
        folded = threading.Event()

        async def talk_with_jordi(session: ScriptedSession) -> Dict[str, Any]:
            session.options["prepare"](session.args[4].start_playback)
            session.audience = Audience("home", "", (owner,))
            session.conversation_id = "2026-11-21T10:00+01:00"
            session.transcript = [("2026-11-21T10:00+01:00", "user", "hola"), ("2026-11-21T10:00+01:00", "assistant", "¡hola!")]
            return {"reason": "audio_ended", "connected": True, "seconds": 3.0}

        loop = self.loop(iter([talk_with_jordi]), talk=talk, consolidate=folded.set)
        loop.start()
        loop.join(5)
        self.assertTrue(folded.wait(5), "the lines go to the summary (and learning) after the conversation")
        turns = talk.snapshot()["turns"]
        self.assertEqual(
            [(turn["conversation"], turn["speaker"], turn["learn"]) for turn in turns],
            [("2026-11-21T10:00+01:00", "jordi", True)] * 2,
        )

    def test_a_conversation_keeps_its_lines_as_whom_it_was_with_alone_and_learns_only_undisturbed(self):
        from opticnerve.live import kept_as
        from opticnerve.memory import Audience
        from opticnerve.people import EMBEDDING_SIZE, save_person

        owner = enroll_owner("Jordi")
        ana = save_person("Ana", "member", ["home"], [[0.0, 1.0] + [0.0] * (EMBEDDING_SIZE - 2)], here_now())
        nobody = Audience("home", "")
        with_owner = Audience("home", "", (owner,))
        # Called from out of view, then found: the owner's, and it may learn.
        self.assertEqual(kept_as(self.config, [nobody, with_owner, nobody]), ("jordi", True))
        # A guest came meanwhile: still the owner's (only they and the owner may hear it), without learning.
        self.assertEqual(kept_as(self.config, [with_owner, Audience("home", "", (owner,), guests=1)]), ("jordi", False))
        # Never with one person alone: the place's.
        self.assertEqual(kept_as(self.config, [nobody, Audience("home", "", (owner, ana))]), (None, False))
        # With two different people alone in turn: not kept.
        self.assertIsNone(kept_as(self.config, [with_owner, Audience("home", "", (ana,))]))
        # A turning head tells nobody: no guest came, the owner's and it learns.
        turning = Audience("home", "", guests=1, looked=False)
        self.assertEqual(kept_as(self.config, [with_owner, turning, with_owner]), ("jordi", True))
        # Ana left the pet's people before it ended: her lines are not kept as the place's.
        with_ana = Audience("home", "", (ana,))
        from opticnerve.people import delete_person

        delete_person("ana")
        self.assertIsNone(kept_as(self.config, [nobody, with_ana]))

    def test_a_fact_kept_on_purpose_is_tied_to_the_line_that_asked_and_one_forgotten_takes_it(self):
        from opticnerve import memory
        from opticnerve.memory import Audience
        from opticnerve.talk import TalkMemory

        owner = enroll_owner("Jordi")
        audience = Audience("home", "", (owner,))
        tea = memory.remember(audience, "Le gusta el té verde.", "person")
        secret = memory.remember(audience, "La llave está bajo la maceta.", "place")
        talk = TalkMemory(here_now, "home")
        at = "2026-11-21T10:00+01:00"

        async def keep_and_forget(session: ScriptedSession) -> Dict[str, Any]:
            session.audience, session.conversation_id = audience, "c1"
            session.transcript = [
                (at, "user", "recuerda que me gusta el té verde"),
                (at, "assistant", "¡anotado!"),
                (at, "user", "la llave está bajo la maceta"),
                (at, "assistant", "vale"),
                (at, "user", "olvida lo de la llave"),
            ]
            # tea: asked before the tool ran; the key: its words were still being transcribed.
            session.kept = [(tea.id, 1, False), (secret.id, 2, True)]
            session.forgotten = [secret.id]
            return {"reason": "audio_ended", "connected": True, "seconds": 3.0}

        loop = self.loop(iter([keep_and_forget]), talk=talk)
        loop.start()
        loop.join(5)
        texts = [turn["text"] for turn in talk.snapshot()["turns"]]
        self.assertNotIn("la llave está bajo la maceta", texts, "the line that asked for a forgotten fact is left out")
        self.assertEqual(len(texts), 4)

        self.assertEqual(memory.get_fact("jordi", "home", 1).lines, (1,))
        self.assertEqual(memory.forget(audience, tea.id)["lines_purged"], 1)

    def test_the_lines_that_said_a_pin_are_not_kept_in_the_place_memory(self):
        from opticnerve.memory import Audience
        from opticnerve.talk import TalkMemory

        owner = enroll_owner("Jordi")
        talk = TalkMemory(here_now, "home")
        at = "2026-11-22T16:00-05:00"

        async def say_the_pin(session: ScriptedSession) -> Dict[str, Any]:
            session.audience, session.conversation_id = Audience("home", "", (owner,)), "c1"
            session.transcript = [
                (at, "user", "mira la oficina"),
                (at, "assistant", "dime tu PIN"),
                (at, "user", "cuatro siete dos uno"),
                (at, "assistant", "aceptado, miro"),
            ]
            session.pin_asks, session.pins_tried = [(3, False)], ["4721"]
            return {"reason": "audio_ended", "connected": True, "seconds": 3.0}

        loop = self.loop(iter([say_the_pin]), talk=talk)
        loop.start()
        loop.join(5)
        texts = [turn["text"] for turn in talk.snapshot()["turns"]]
        self.assertEqual(texts, ["mira la oficina", "dime tu PIN", "aceptado, miro"])

    def test_the_session_waits_at_the_voice_gate_with_the_pet_input_gate(self):
        seen: Dict[str, Any] = {}

        async def inspect(session: ScriptedSession) -> Dict[str, Any]:
            seen.update(session.options)
            return {"reason": "audio_ended", "connected": False}

        loop = self.loop(iter([inspect]), self_gate=lambda: "speaking")
        loop.start()
        loop.join(5)
        self.assertEqual(seen["gate"], "voice")
        self.assertEqual(seen["idle_timeout"], 20.0)
        self.assertEqual(seen["input_gate"](), "speaking")
        self.assertEqual(self.engine.calls, ["stop"])  # nobody spoke: the pet was never paused
        self.assertEqual(loop.conversations, 0)

    def test_stop_ends_a_session_waiting_at_the_gate(self):
        loop = self.loop(iter([wait_for_stop]))
        loop.start()
        self.assertTrue(wait_for(lambda: loop._session is not None))
        loop.stop()
        loop.join(5)
        self.assertEqual(self.engine.calls, ["stop"])

    def test_a_failure_gives_the_body_back_stops_the_pet_and_is_raised(self):
        loop = self.loop(iter([fail_after_taking_the_body]))
        loop.start()
        with self.assertRaisesRegex(RuntimeError, "provider closed the socket"):
            loop.join(5)
        self.assertEqual(self.engine.calls, ["pause", "resume", "stop"])
        self.assertIn("conversation_error", self.types())

    def test_a_used_up_budget_keeps_only_the_pet(self):
        usage.charge(usage.today(), 5.0, new_session=True)

        def never(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("no session may start without budget")

        loop = self.loop(iter([never]))
        loop.start()
        self.assertTrue(wait_for(lambda: "conversations_paused" in self.types()))
        time.sleep(0.05)
        loop.stop()
        loop.join(5)
        self.assertEqual(self.types().count("conversations_paused"), 1)
        self.assertEqual(self.providers, 0)

    def test_call_opens_the_waiting_session_without_a_voice(self):
        async def wait_for_call(session: ScriptedSession) -> Dict[str, Any]:
            while not session.opened:
                await asyncio_sleep()
            session.options["prepare"](session.args[4].start_playback)
            return {"reason": "idle_timeout", "connected": True, "seconds": 2.0}

        loop = self.loop(iter([wait_for_call, wait_for_stop]))
        self.assertEqual(loop.call("too early"), "busy")
        loop.start()
        self.assertTrue(wait_for(lambda: loop._session is not None))
        self.assertEqual(loop.call("[say hello]"), "opening")
        self.assertTrue(wait_for(lambda: loop.conversations == 1))
        loop.stop()
        loop.join(5)
        self.assertEqual(self.engine.calls, ["pause", "resume", "stop"])

    def test_quiet_hours_keep_the_gate_closed(self):
        with temp_home({"OPTICNERVE_QUIET_HOURS": "23:00-08:00"}):
            config = Config.load()
        loop = ConversationLoop(
            config,
            engine=self.engine,
            body=object(),
            voice=self.voice,
            mic=object(),
            make_provider=self.make_provider,
            self_gate=lambda: None,
            session_options={"daily_budget_minutes": 5.0},
            log=self.records.append,
            wall_minute=lambda: 23 * 60 + 30,
        )
        self.assertEqual(loop._input_gate(), "quiet_hours")
        self.assertEqual(loop.call("[say hello]"), "quiet_hours")
        loop._wall_minute = lambda: 12 * 60
        self.assertIsNone(loop._input_gate())

    def test_the_quiet_hours_of_the_gate_are_those_of_the_camera_place(self):
        # 23:30 UTC: 00:30 in Mollet (quiet), 18:30 in Miami (not), whatever this computer's zone.
        gates = {}
        for zone in ("Europe/Madrid", "America/New_York"):
            with temp_home({"OPTICNERVE_QUIET_HOURS": "22:00-08:00", "OPTICNERVE_TIMEZONE": zone}):
                config = Config.load()
            loop = ConversationLoop(
                config,
                engine=self.engine,
                body=object(),
                voice=self.voice,
                mic=object(),
                make_provider=self.make_provider,
                self_gate=lambda: None,
                session_options={"daily_budget_minutes": 5.0},
                log=self.records.append,
            )
            with patch("opticnerve.config.datetime", frozen_datetime(datetime(2026, 11, 21, 23, 30, tzinfo=timezone.utc))):
                gates[zone] = loop._input_gate()
        self.assertEqual(gates, {"Europe/Madrid": "quiet_hours", "America/New_York": None})


class FakeGate:
    """The voice gate of the silent replies: a chunk starting with b"V" is a voice (when trusted)."""

    def __init__(self, rate: int, noise_rms: Optional[float] = None) -> None:
        self.fed: List[bytes] = []

    def feed(self, chunk: bytes, rms: float, trusted: bool = True) -> bool:
        if not trusted:
            self.reset()
            return False
        self.fed.append(chunk)
        return chunk.startswith(b"V")

    def preroll(self) -> List[bytes]:
        return list(self.fed)

    def reset(self) -> None:
        self.fed.clear()


class FakeMic:
    sample_rate = RATE

    def __init__(self) -> None:
        self.queue: "queue.Queue[Any]" = queue.Queue()
        self.unsubscribed = False
        self.ended = False

    def subscribe(self, maxsize: int = 200) -> "queue.Queue[Any]":
        return self.queue

    def unsubscribe(self, subscriber: Any) -> None:
        self.unsubscribed = True

    def level(self) -> float:
        return 0.0

    def hear(self, *chunks: bytes, ago: float = 0.0) -> None:
        for chunk in chunks:
            self.queue.put((time.monotonic() - ago, chunk, 0.1))


class FakeHeadBody:
    def __init__(self) -> None:
        self.gestures: List[str] = []
        self.moving_now = False
        self.since = float("inf")
        self.on_gesture: Optional[Callable[[str], None]] = None

    def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
        if self.on_gesture is not None:
            self.on_gesture(name)
        self.gestures.append(name)
        return {"gesture": name}

    def moving(self) -> bool:
        return self.moving_now

    def seconds_since_motion(self) -> float:
        return 0.0 if self.moving_now else self.since


class FakeAttention:
    def __init__(self, looking: bool = False, named: Optional[bool] = None) -> None:
        self.is_looking = looking
        self.named = named
        self.heard: List[int] = []
        self.on_look: Optional[Callable[[], None]] = None
        self.on_name: Optional[Callable[[], None]] = None

    def looking(self) -> bool:
        if self.on_look is not None:
            self.on_look()
        return self.is_looking

    def name_in(self, pcm: bytes, rate: int) -> Optional[bool]:
        self.heard.append(len(pcm))
        if self.on_name is not None:
            self.on_name()
        return self.named


class FakeGaze:
    turns = 2

    def __init__(self) -> None:
        self.calls: List[str] = []

    def begin(self, gestures: bool = False) -> None:
        self.calls.append("begin")

    def end(self) -> None:
        self.calls.append("end")


class FakeSeat:
    def __init__(self, answering: Optional[str] = None) -> None:
        self.answering = answering
        self.claims: List[float] = []
        self.released = 0

    def claim(self, heard_seconds: float) -> Optional[str]:
        self.claims.append(heard_seconds)
        return self.answering

    def release(self) -> None:
        self.released += 1


# Half a second of audio at RATE: five of them are as long as the pet listens for its name.
HALF_SECOND = bytes(RATE)


class SilentRepliesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch("opticnerve.live.VoiceGate", FakeGate))
        self.engine = FakeEngine()
        self.body = FakeHeadBody()
        self.mic = FakeMic()
        self.gaze = FakeGaze()
        self.records: List[Dict[str, Any]] = []
        self.events: List[Any] = []

    def replies(self, **options: Any) -> SilentReplies:
        options.setdefault("idle_timeout", 0.08)
        replies = SilentReplies(
            engine=self.engine,
            body=self.body,
            mic=self.mic,
            log=self.records.append,
            gaze=self.gaze,
            notify=self.events.append,
            **options,
        )
        replies.start()
        self.addCleanup(lambda: (replies.stop(), replies._thread.join(5)))
        return replies

    def finish(self, replies: SilentReplies) -> None:
        replies.stop()
        replies.join(5)

    def of_type(self, kind: str) -> List[Dict[str, Any]]:
        return [record for record in self.records if record["type"] == kind]

    def test_someone_facing_the_pet_gets_a_nod_and_the_body_comes_back_after_silence(self):
        # Heard while the head nods: the motor, dropped, so it neither keeps the answer going nor gets a gesture.
        self.body.on_gesture = lambda name: self.mic.hear(b"V motor")
        replies = self.replies(
            attention=FakeAttention(looking=True), seek=lambda check: self.fail("no search for someone facing it")
        )
        self.mic.hear(b"V hello")
        self.assertTrue(wait_for(lambda: self.of_type("reply")))
        self.finish(replies)
        self.assertEqual(self.engine.calls, ["pause", "resume", "stop"])
        self.assertEqual(self.body.gestures, ["yes"])
        self.assertEqual(self.gaze.calls, ["begin", "end"])
        self.assertEqual([(event.kind, event.data) for event in self.events], [("called", {"by": "looking"})])
        reply = self.of_type("reply")[0]
        self.assertEqual((reply["by"], reply["looked_for"], reply["gestures"], reply["gaze_turns"]), ("looking", False, 1, 2))
        self.assertEqual(replies.answered, 1)
        self.assertTrue(self.mic.unsubscribed)

    def test_its_name_makes_it_look_for_whoever_called_and_other_voices_get_nothing(self):
        attention = FakeAttention(named=False)
        sought: List[str] = []
        replies = self.replies(attention=attention, seek=lambda check: sought.append("seek") or argparse.Namespace(how="face"))
        self.mic.hear(b"V chatter", *[HALF_SECOND] * 5)
        self.assertTrue(wait_for(lambda: self.of_type("reply_ignored")))
        self.assertEqual(attention.heard, [len(b"V chatter") + 5 * len(HALF_SECOND)])
        self.assertEqual(self.engine.calls, [])
        attention.named = True
        self.mic.hear(b"V Mochi, are you there?", *[HALF_SECOND] * 5)
        self.assertTrue(wait_for(lambda: self.of_type("reply")))
        self.finish(replies)
        self.assertEqual(sought, ["seek"])
        self.assertEqual(self.body.gestures, ["yes"])
        reply = self.of_type("reply")[0]
        self.assertEqual((reply["by"], reply["looked_for"], reply["found"]), ("name", True, "face"))
        self.assertIn("or says my name", self.of_type("reply_ignored")[0]["note"])

    def test_a_failed_search_still_gets_its_nod(self):
        def seek(check: Callable[[], None]) -> Any:
            raise RuntimeError("ChatGPT is busy")

        replies = self.replies(attention=FakeAttention(named=True), seek=seek)
        self.mic.hear(b"V Mochi?", *[HALF_SECOND] * 5)
        self.assertTrue(wait_for(lambda: self.of_type("reply")))
        self.finish(replies)
        self.assertEqual(self.of_type("reply_seek_error")[0]["error"], "ChatGPT is busy")
        self.assertEqual(self.body.gestures, ["yes"])
        self.assertIsNone(self.of_type("reply")[0]["found"])

    def test_a_stop_while_it_hears_its_name_or_looks_for_whoever_called_moves_nothing_more(self):
        attention = FakeAttention(named=True)
        replies = self.replies(attention=attention, seek=lambda check: self.fail("stopped first"))
        attention.on_name = replies.stop
        self.mic.hear(b"V Mochi?", *[HALF_SECOND] * 5)
        replies.join(5)
        self.assertEqual((self.engine.calls, self.body.gestures), (["stop"], []))

        self.engine.calls.clear()
        holder: Dict[str, SilentReplies] = {}

        def seek(check: Callable[[], None]) -> Any:
            holder["replies"].stop()  # Ctrl-C while the head turns around the room
            check()

        holder["replies"] = replies = self.replies(attention=FakeAttention(named=True), seek=seek)
        self.mic.hear(b"V Mochi?", *[HALF_SECOND] * 5)
        replies.join(5)
        self.assertEqual((self.engine.calls, self.body.gestures), (["pause", "resume", "stop"], []))
        self.assertEqual((self.of_type("reply")[0]["stopped"], replies.answered), (True, 0))

    def test_nothing_heard_while_the_head_moved_or_settled_is_a_voice_for_it(self):
        attention = FakeAttention(named=True)
        # The head starts to turn while it listens for its name: what follows is its motor.
        attention.on_look = lambda: setattr(self.body, "moving_now", True)
        replies = self.replies(attention=attention)
        self.mic.hear(b"V Mochi?", *[HALF_SECOND] * 5)
        self.assertTrue(wait_for(lambda: self.mic.queue.empty()))
        self.body.moving_now = False
        # Read now, but captured a second ago, when the head had not settled yet (it stopped 0.1 s ago).
        self.body.since = 0.1
        attention.on_look = None
        self.mic.hear(b"V motor", ago=1.0)
        time.sleep(0.08)
        self.finish(replies)
        self.assertEqual((attention.heard, self.engine.calls), ([], ["stop"]))

    def test_a_file_that_ends_ends_the_replies_and_a_failed_nod_counts_no_reply(self):
        replies = self.replies()
        self.mic.ended = True
        self.mic.queue.put(None)
        replies.join(5)
        self.assertEqual([record["type"] for record in self.records], ["replies_end"])

        def broken(name: str) -> None:
            raise RuntimeError("ONVIF: the camera does not answer")

        self.mic.ended = False
        self.body.on_gesture = broken
        replies = self.replies()
        self.mic.hear(b"V hello")
        with self.assertRaisesRegex(RuntimeError, "does not answer"):
            replies.join(5)
        self.assertEqual((replies.answered, self.of_type("reply")), (0, []))
        self.assertEqual(self.engine.calls[-3:], ["pause", "resume", "stop"])

    def test_while_they_keep_talking_it_gestures_now_and_then_but_not_to_its_own_motor(self):
        def talk_on(name: str) -> None:
            if not self.body.gestures:  # the nod, before it is listed
                threading.Timer(0.05, self.mic.hear, args=(b"V and then",)).start()

        self.body.on_gesture = talk_on
        with patch("opticnerve.live.LISTEN_GESTURE_SECONDS", 0.0):
            replies = self.replies(attention=FakeAttention(looking=True), idle_timeout=0.15)
            self.mic.hear(b"V hello")
            self.assertTrue(wait_for(lambda: self.of_type("reply")))
            self.body.moving_now = True
            self.mic.hear(b"V hello")  # heard while the head moves: never a voice
            time.sleep(0.08)
            self.finish(replies)
        self.assertEqual(self.body.gestures[0], "yes")
        self.assertEqual(len(self.body.gestures), 2)
        self.assertIn(self.body.gestures[1], ("listen", "yes", "curious"))
        self.assertEqual(len(self.of_type("reply")), 1)

    def test_a_voice_another_camera_of_the_place_answers_is_left_to_it(self):
        seat = FakeSeat(answering="office")
        replies = self.replies(attention=FakeAttention(looking=True), seat=seat)
        self.mic.hear(b"V hello")
        self.assertTrue(wait_for(lambda: self.of_type("reply_ignored")))
        self.finish(replies)
        self.assertEqual(self.engine.calls, ["stop"])
        self.assertEqual(len(seat.claims), 1)
        self.assertIn("'office'", self.of_type("reply_ignored")[0]["note"])
        seat.answering = None
        replies = self.replies(attention=FakeAttention(looking=True), seat=seat)
        self.mic.hear(b"V hello")
        self.assertTrue(wait_for(lambda: self.of_type("reply")))
        self.finish(replies)
        self.assertEqual(seat.released, 1)

    def test_any_voice_without_an_attention_check_and_the_audio_ending_fails_the_run(self):
        replies = self.replies()
        self.mic.hear(b"V hello")
        self.assertTrue(wait_for(lambda: self.of_type("reply")))
        self.assertEqual(self.of_type("reply")[0]["by"], "voice")
        self.mic.queue.put(None)
        with self.assertRaisesRegex(RuntimeError, "The audio source ended"):
            replies.join(5)
        self.assertEqual(self.engine.calls[-1], "stop")
        self.assertEqual(self.of_type("reply_error")[0]["error"], "The audio source ended")


class LiveSettingsTests(unittest.TestCase):
    def test_live_rules_leave_the_voice_to_the_conversation(self):
        with temp_home():
            rules = load_rules(Config.load())
        self.assertIn("hear-you", [rule.name for rule in rules.rules])
        kept, replaced = live_rules(rules)
        self.assertEqual(replaced, ("hear-you",))
        self.assertNotIn("hear-you", [rule.name for rule in kept.rules])
        self.assertIn("hear-you", kept.disabled)
        self.assertEqual(len(kept.rules), len(rules.rules) - 1)

    def test_speaker_volume_and_mic_gain_are_validated(self):
        with temp_home():
            config = Config.load()
        self.assertEqual(config.speaker_volume, 1.0)
        self.assertEqual(config.mic_gain_db, 0.0)
        self.assertEqual(mic_gain_args(config), [])
        with temp_home({"OPTICNERVE_SPEAKER_VOLUME": "35", "OPTICNERVE_MIC_GAIN_DB": "12"}):
            config = Config.load()
        self.assertAlmostEqual(config.speaker_volume, 0.35)
        self.assertEqual(mic_gain_args(config), ["-af", "volume=12dB"])
        for env, message in (
            ({"OPTICNERVE_SPEAKER_VOLUME": "0"}, "OPTICNERVE_SPEAKER_VOLUME must be within 1..100"),
            ({"OPTICNERVE_SPEAKER_VOLUME": "loud"}, "OPTICNERVE_SPEAKER_VOLUME must be a number"),
            ({"OPTICNERVE_MIC_GAIN_DB": "31"}, "OPTICNERVE_MIC_GAIN_DB must be within -20..30"),
        ):
            with temp_home(env), self.assertRaisesRegex(ConfigError, message):
                Config.load()

    def test_clips_get_a_cached_quieter_copy_below_full_volume(self):
        runs: List[List[str]] = []

        def fake_run(command: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
            runs.append(command)
            Path(command[-1]).write_bytes(b"quiet")
            return subprocess.CompletedProcess(command, 0, "", "")

        with temp_home() as home:
            clip = home / "hello.wav"
            clip.write_bytes(b"loud")
            self.assertEqual(volume_adjusted_clip(Config.load(), clip), clip)
        with temp_home({"OPTICNERVE_SPEAKER_VOLUME": "50"}) as home:
            clip = home / "hello.wav"
            clip.write_bytes(b"loud")
            config = Config.load()
            with patch("opticnerve.speaker.subprocess.run", side_effect=fake_run):
                quiet = volume_adjusted_clip(config, clip)
                self.assertEqual(volume_adjusted_clip(config, clip), quiet)
            self.assertEqual(len(runs), 1)
            self.assertIn("volume=0.5000", runs[0])
            self.assertTrue(quiet.name.endswith("-v50.wav"))
            self.assertEqual(quiet.read_bytes(), b"quiet")
            self.assertEqual(clip.read_bytes(), b"loud")

    def test_live_command_options(self):
        args = build_parser().parse_args(["live"])
        self.assertEqual(args.vision, "on-demand")
        self.assertFalse(args.proactive_vision)
        self.assertEqual(args.idle_timeout, 20.0)
        self.assertIsNone(args.provider)
        self.assertIsNone(args.transport)
        self.assertIsNone(args.speech_eagerness)
        self.assertIsInstance(args, argparse.Namespace)
        rtc_args = build_parser().parse_args(
            ["live", "--provider", "openai-live", "--transport", "webrtc", "--speech-eagerness", "low", "--proactive-vision"]
        )
        self.assertEqual((rtc_args.provider, rtc_args.transport, rtc_args.speech_eagerness), ("openai-live", "webrtc", "low"))
        self.assertTrue(rtc_args.proactive_vision)

    def test_live_mute_needs_no_key_and_refuses_what_only_conversations_use(self):
        from opticnerve.commands.live import LiveCamera, cmd_live
        from opticnerve.hub import PlaceHub

        parser = build_parser()
        with temp_home(CAMERA_ENV):
            config = Config.load()
            for extra, message in (
                (["--greet", "--mind", "chatgpt"], "--greet opens a conversation"),
                (["--provider", "openai", "--no-barge-in"], "drop --provider, --no-barge-in"),
                (["--speaker-stream", "tapo"], "drop --speaker-stream"),
                (["--proactive-vision"], "drop --proactive-vision"),
                (["--transport", "webrtc"], "drop --transport"),
                (["--speech-eagerness", "low"], "drop --speech-eagerness"),
            ):
                with self.assertRaisesRegex(ConfigError, message):
                    cmd_live(config, parser.parse_args(["live", "--mute", *extra]))
            with self.assertRaisesRegex(ConfigError, "drop --discreet"):
                cmd_live(config, parser.parse_args(["live", "--mute", "--discreet"]))
            with patch("opticnerve.realtime.require_websockets_connect"):
                with self.assertRaisesRegex(ConfigError, "only speaks when someone talks to it"):
                    cmd_live(config, parser.parse_args(["live", "--discreet", "--greet", "--mind", "chatgpt"]))
                with self.assertRaisesRegex(ConfigError, "drop --discreet or --proactive-vision"):
                    cmd_live(config, parser.parse_args(["live", "--discreet", "--proactive-vision"]))
            hub = PlaceHub(config.place, lambda record: None, tag=False, learns=False)
            # Only the name: without a local STT nothing could ever open a conversation.
            with patch("opticnerve.live.local_transcriber", return_value=None):
                with self.assertRaisesRegex(ConfigError, "--open-on name .* needs a local STT"):
                    LiveCamera(config, parser.parse_args(["live", "--mute", "--open-on", "name"]), hub, None, [])
            heard: List[Any] = []
            with patch("opticnerve.live.local_transcriber", return_value=lambda pcm, rate: heard.append((len(pcm), rate))):
                camera = LiveCamera(config, parser.parse_args(["live", "--mute"]), hub, None, [])
            self.assertEqual((camera.probe, camera.provider_name, camera.recognizer, camera.elsewhere), (None, None, None, None))
            # The name check's model ran once on the included clip, before anything opened.
            self.assertEqual(len(heard), 1)
            self.assertGreater(heard[0][0], 16000)
            # With conversations: the provider is checked first (keys, vision) and gets the camera's image setting.
            probe = argparse.Namespace(web_search=True, model="test", input_rate=16000, output_rate=24000, seeds_history=False)
            with patch("opticnerve.realtime.create_provider", return_value=probe) as create:
                camera = LiveCamera(config, parser.parse_args(["live", "--vision", "off"]), hub, None, [])
            self.assertIs(camera.probe, probe)
            self.assertEqual(create.call_args.kwargs["vision"], "off")
            self.assertEqual(create.call_args.kwargs["transport"], "websocket")
            self.assertEqual(create.call_args.kwargs["speech_eagerness"], "")
            # WebRTC transport and speech_eagerness pass through to create_provider (no standby_seconds in live).
            probe_rtc = argparse.Namespace(
                name="openai-live",
                web_search=True,
                model="gpt-live-1.2",
                input_rate=8000,
                output_rate=8000,
                seeds_history=True,
                supports_proactive_video=True,
            )
            with (
                patch("opticnerve.realtime.create_provider", return_value=probe_rtc) as create_rtc,
                patch("opticnerve.pet.senses.require_vision"),
            ):
                LiveCamera(
                    config,
                    parser.parse_args(
                        [
                            "live",
                            "--provider",
                            "openai-live",
                            "--transport",
                            "webrtc",
                            "--speech-eagerness",
                            "high",
                            "--proactive-vision",
                        ]
                    ),
                    hub,
                    None,
                    [],
                )
            self.assertEqual(create_rtc.call_args.kwargs["transport"], "webrtc")
            self.assertEqual(create_rtc.call_args.kwargs["speech_eagerness"], "high")
            self.assertNotIn("standby_seconds", create_rtc.call_args.kwargs)
            # OPTICNERVE_SHARE_IMAGES=false rejects --proactive-vision before opening any device.
            import dataclasses

            no_images = dataclasses.replace(config, share_images=False)
            with patch("opticnerve.realtime.require_websockets_connect"):
                with self.assertRaisesRegex(ConfigError, "image sharing off"):
                    cmd_live(no_images, parser.parse_args(["live", "--proactive-vision"]))
            with patch("opticnerve.realtime.create_provider", return_value=probe_rtc):
                with self.assertRaisesRegex(ConfigError, "image sharing off"):
                    LiveCamera(no_images, parser.parse_args(["live", "--proactive-vision"]), hub, None, [])
            # --transport webrtc does not require websockets.connect before device validation.
            with patch("opticnerve.realtime.require_websockets_connect", side_effect=AssertionError("should not require ws")):
                with self.assertRaisesRegex(ConfigError, "--duration"):
                    cmd_live(config, parser.parse_args(["live", "--transport", "webrtc", "--duration", "0"]))
            # Invalid provider/transport/eagerness combinations and missing proactive-vision extras fail BEFORE LiveControl.
            with patch("opticnerve.panel.live_control.LiveControl", side_effect=AssertionError("must fail before LiveControl")):
                with self.assertRaisesRegex(ConfigError, "requires --provider openai-live"):
                    cmd_live(config, parser.parse_args(["live", "--provider", "gemini", "--transport", "webrtc"]))
                with patch("opticnerve.realtime.require_websockets_connect"):
                    with self.assertRaisesRegex(ConfigError, "requires --provider openai-live"):
                        cmd_live(config, parser.parse_args(["live", "--provider", "gemini", "--speech-eagerness", "low"]))
                with (
                    patch("opticnerve.realtime.create_provider", return_value=probe_rtc),
                    patch("opticnerve.pet.senses.require_vision", side_effect=ConfigError("Install vision extras")),
                ):
                    with self.assertRaisesRegex(ConfigError, "Install vision extras"):
                        cmd_live(
                            config,
                            parser.parse_args(
                                ["live", "--provider", "openai-live", "--transport", "webrtc", "--proactive-vision"]
                            ),
                        )
            with patch("opticnerve.realtime.create_provider", return_value=probe):
                with self.assertRaisesRegex(ConfigError, "Gemini 4 Live"):
                    LiveCamera(config, parser.parse_args(["live", "--proactive-vision"]), hub, None, [])
                probe.continuous = True
                with self.assertRaisesRegex(ConfigError, "--no-barge-in"):
                    LiveCamera(config, parser.parse_args(["live", "--no-barge-in"]), hub, None, [])

    def test_the_minds_still_camera_takes_the_place_of_the_recognition_stream(self):
        from opticnerve.commands.live import LiveCamera

        events: List[str] = []

        class Feed:
            @contextlib.contextmanager
            def lent(self):
                events.append("keyframes closed")
                yield
                events.append("keyframes opened")

        class Still:
            def __init__(self, config, body):
                self.body = body

            def __enter__(self):
                events.append("still opened")
                return self

            def __exit__(self, *exc_info):
                events.append("still closed")

        camera = argparse.Namespace(keyframes=Feed(), config="config", body="body")
        with patch("opticnerve.mind.panorama.StillCamera", Still):
            with LiveCamera._lent_still_camera(camera) as still:
                self.assertEqual(still.body, "body")
        # The camera serves three streams at a time: one closes before the other opens, both ways.
        self.assertEqual(events, ["keyframes closed", "still opened", "still closed", "keyframes opened"])

    def test_live_refuses_before_opening_devices_without_a_key(self):
        from opticnerve.cli import main

        with temp_home(CAMERA_ENV), patch("opticnerve.body.body_lock") as lock:
            with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                code = main(["live"])
        self.assertNotEqual(code, 0)
        self.assertIn("GEMINI_API_KEY", stderr.getvalue())
        lock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
