"""One process per place (hub.py): which camera answers a voice, the mosaic of every camera, 'live --place'."""

import argparse
import json
import math
import threading
import time
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:  # the vision extra is optional
    cv2 = np = None

from opticnerve.body import RecordingBody, pcm16_rms
from opticnerve.commands.live import live_cameras
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.hub import (
    CARRIED_CHARS,
    ENV_CAMERA,
    FACE_BONUS_DB,
    HANDOFF_MARGIN_DB,
    HEARD_SNR_DB,
    PlaceHub,
    VoiceArbiter,
    carried_text,
    mosaic_jpeg,
    voice_snr_db,
)
from opticnerve.live import ConversationLoop, SharedVoice
from opticnerve.memory import Audience
from opticnerve.people import EMBEDDING_SIZE, save_person
from opticnerve.realtime import VisionState
from opticnerve.realtime.tools import ToolRunner, build_instructions, build_tools

from .helpers import CAMERA_ENV, enroll_owner, here_now, temp_home
from .test_live import FakeBus, FakeEngine, ScriptedSession, wait_for, wait_for_stop
from .test_realtime import MIC_RATE, OUT_RATE, FakeMic, FakeOut, FakeProvider, square


def room(noise: float, voice: float, noise_seconds: float = 3.0, voice_seconds: float = 1.0) -> bytes:
    """A quiet room, then a voice: 20 ms chunks of constant loudness."""
    return square(noise) * int(noise_seconds * 50) + square(voice) * int(voice_seconds * 50)


class RingMic:
    """A microphone whose last seconds are ``pcm``."""

    def __init__(self, pcm: bytes, rate: int = MIC_RATE, buffer_seconds: float = 10.0):
        self.pcm = pcm
        self.sample_rate = rate
        self.buffer_seconds = buffer_seconds

    def recent(self, seconds: float) -> bytes:
        return self.pcm[-int(seconds * self.sample_rate) * 2 :]


def claim_together(arbiter: VoiceArbiter, claims: Dict[str, Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """Every camera of ``claims`` claims at once, from its own thread; what each was told."""
    results: Dict[str, Optional[str]] = {}
    start = threading.Barrier(len(claims))

    def claim(name: str, options: Dict[str, Any]) -> None:
        start.wait()
        results[name] = arbiter.claim(name, **options)

    threads = [threading.Thread(target=claim, args=(name, options)) for name, options in claims.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    return results


class SnrTests(unittest.TestCase):
    def test_a_voice_stands_higher_over_the_floor_where_it_is_nearer_whatever_the_gain(self):
        near = voice_snr_db(room(0.002, 0.08), MIC_RATE, 1.0)
        far = voice_snr_db(room(0.002, 0.01), MIC_RATE, 1.0)
        self.assertGreater(near, far + 10)
        self.assertAlmostEqual(voice_snr_db(room(0.004, 0.16), MIC_RATE, 1.0), near, delta=0.5, msg="twice the gain")
        self.assertLess(voice_snr_db(room(0.002, 0.002), MIC_RATE, 1.0), HEARD_SNR_DB, "a quiet room hears no voice")
        self.assertEqual(voice_snr_db(b"", MIC_RATE, 1.0), 0.0)


class BlockingMic(RingMic):
    """A microphone whose first read waits until ``go`` is set (and tells ``reading``): a slow read."""

    def __init__(self, pcm: bytes):
        super().__init__(pcm)
        self.reading = threading.Event()
        self.go = threading.Event()

    def recent(self, seconds: float) -> bytes:
        if not self.go.is_set():
            self.reading.set()
            if not self.go.wait(5):
                raise AssertionError("the read was never let go")
        return super().recent(seconds)


class ArbiterTests(unittest.TestCase):
    def seats(self, arbiter: VoiceArbiter, looking: Optional[Dict[str, bool]] = None, **mics: Any) -> Dict[str, Any]:
        self.speaking: Dict[str, bool] = {name: False for name in mics}
        self.played: Dict[str, float] = {name: 0.0 for name in mics}
        looking = looking or {}
        return {
            name: arbiter.seat(
                name,
                mic if isinstance(mic, RingMic) else RingMic(mic),
                lambda name=name: self.speaking[name],
                lambda seconds, name=name: self.played[name],
                (lambda name=name: looking[name]) if name in looking else None,
            )
            for name, mic in mics.items()
        }

    def test_two_cameras_hearing_one_voice_leave_it_to_the_one_that_hears_it_best(self):
        arbiter = VoiceArbiter(window_seconds=0.3)
        self.seats(arbiter, salon=room(0.002, 0.08), kitchen=room(0.002, 0.01))
        told = claim_together(arbiter, {"salon": {"heard_seconds": 1.0}, "kitchen": {"heard_seconds": 1.0}})
        self.assertEqual(told, {"salon": None, "kitchen": "salon"})
        self.assertEqual(arbiter.talking(), ["salon"])
        # The voice goes on and opens the kitchen's gate again: the salon hears it too, so at once no.
        started = time.monotonic()
        self.assertEqual(arbiter.claim("kitchen", 1.0), "salon")
        self.assertLess(time.monotonic() - started, 0.3, "no arbitration round while the salon talks")
        arbiter.release("salon")
        self.assertEqual(arbiter.talking(), [])

    def test_someone_looking_at_a_camera_counts_more_than_a_little_more_signal(self):
        arbiter = VoiceArbiter(window_seconds=0.3)
        self.seats(arbiter, {"salon": False, "kitchen": True}, salon=room(0.002, 0.06), kitchen=room(0.002, 0.05))
        self.assertLess(20 * math.log10(0.06 / 0.05), FACE_BONUS_DB)
        told = claim_together(arbiter, {"salon": {"heard_seconds": 1.0}, "kitchen": {"heard_seconds": 1.0}})
        self.assertEqual(told, {"salon": "kitchen", "kitchen": None})

    def test_a_voice_the_talking_camera_does_not_hear_may_open_a_conversation_of_its_own(self):
        arbiter = VoiceArbiter(window_seconds=0.05)
        seats = self.seats(arbiter, salon=room(0.002, 0.002), bedroom=room(0.002, 0.08))
        self.assertIsNone(seats["salon"].hold())
        self.assertIsNone(arbiter.claim("bedroom", 1.0), "someone in another room")
        self.assertEqual(sorted(arbiter.talking()), ["bedroom", "salon"])

    def test_a_camera_alone_answers_at_once(self):
        arbiter = VoiceArbiter(window_seconds=5.0)
        self.seats(arbiter, salon=room(0.002, 0.002))
        started = time.monotonic()
        self.assertIsNone(arbiter.claim("salon", 1.0))
        self.assertLess(time.monotonic() - started, 1.0)
        with self.assertRaisesRegex(RuntimeError, "already has a seat"):
            arbiter.seat("salon", RingMic(b""), lambda: False, lambda seconds: 0.0)

    def test_the_pet_opens_a_conversation_itself_only_while_no_other_camera_talks(self):
        arbiter = VoiceArbiter(window_seconds=0.01)
        seats = self.seats(arbiter, salon=room(0.002, 0.002), kitchen=room(0.002, 0.002))
        self.assertIsNone(seats["salon"].hold())
        self.assertEqual(seats["kitchen"].hold(), "salon")
        self.assertEqual(seats["salon"].hold(), "salon", "it talks already")
        seats["salon"].unhold()
        self.assertEqual(arbiter.talking(), [])
        # A voice answered at the salon between the hold and an opening that failed keeps its own hold.
        self.assertIsNone(seats["salon"].hold())
        time.sleep(0.002)
        self.assertIsNone(arbiter.claim("salon", 1.0))
        seats["salon"].unhold()
        self.assertEqual(arbiter.talking(), ["salon"])
        seats["salon"].release()
        self.assertEqual(arbiter.talking(), [])

    def test_no_camera_opens_on_a_sound_another_camera_of_the_place_plays(self):
        arbiter = VoiceArbiter()
        seats = self.seats(arbiter, salon=room(0.002, 0.002), kitchen=room(0.002, 0.002))
        self.assertIsNone(seats["salon"].speaking_elsewhere())
        self.speaking["kitchen"] = True
        self.assertEqual(seats["salon"].speaking_elsewhere(), "speaking_at:kitchen")
        self.assertIsNone(seats["kitchen"].speaking_elsewhere(), "its own sounds are its own gate's")
        # Its gate may open on chunks that waited while the name was checked: what the kitchen played during
        # the voice (and its echo) counts too, after it stopped.
        self.speaking["kitchen"] = False
        self.played["kitchen"] = 0.2
        self.assertEqual(arbiter.claim("salon", 1.0), "kitchen")
        self.assertEqual(arbiter.talking(), [])

    def test_a_camera_that_took_the_voice_while_another_measured_keeps_it_alone(self):
        arbiter = VoiceArbiter(window_seconds=0.05)
        slow = BlockingMic(room(0.002, 0.08))
        self.seats(arbiter, salon=room(0.002, 0.08), kitchen=slow)
        told: Dict[str, Optional[str]] = {}
        kitchen = threading.Thread(target=lambda: told.update(kitchen=arbiter.claim("kitchen", 1.0)))
        kitchen.start()
        self.assertTrue(slow.reading.wait(5), "the kitchen measures its microphone")
        self.assertIsNone(arbiter.claim("salon", 1.0), "the salon wins its own round meanwhile")
        slow.go.set()
        kitchen.join(5)
        self.assertEqual(told, {"kitchen": "salon"}, "the salon talks and hears the voice: the kitchen leaves it")
        self.assertEqual(arbiter.talking(), ["salon"])

    def test_a_voice_is_answered_when_the_talking_camera_lets_go_while_it_is_measured(self):
        arbiter = VoiceArbiter(window_seconds=0.05)
        slow = BlockingMic(room(0.002, 0.08))
        seats = self.seats(arbiter, salon=slow, kitchen=room(0.002, 0.08))
        self.assertIsNone(seats["salon"].hold())
        told: Dict[str, Optional[str]] = {}
        kitchen = threading.Thread(target=lambda: told.update(kitchen=arbiter.claim("kitchen", 1.0)))
        kitchen.start()
        self.assertTrue(slow.reading.wait(5), "the kitchen measures the talking salon's microphone")
        seats["salon"].release()
        slow.go.set()
        kitchen.join(5)
        self.assertEqual(told, {"kitchen": None}, "the salon's conversation ended: the voice is the kitchen's")
        self.assertEqual(arbiter.talking(), ["kitchen"])

    def test_a_conversation_the_pet_opens_elsewhere_during_a_round_takes_no_voice_it_does_not_hear(self):
        arbiter = VoiceArbiter(window_seconds=0.3)
        seats = self.seats(arbiter, salon=room(0.002, 0.002), kitchen=room(0.002, 0.08))
        told: Dict[str, Optional[str]] = {}
        kitchen = threading.Thread(target=lambda: told.update(kitchen=arbiter.claim("kitchen", 1.0)))
        kitchen.start()
        time.sleep(0.1)
        self.assertIsNone(seats["salon"].hold(), "the pet greets someone at the salon")
        kitchen.join(5)
        self.assertEqual(told, {"kitchen": None})
        self.assertEqual(sorted(arbiter.talking()), ["kitchen", "salon"])


def seat_quiet(arbiter: VoiceArbiter, looking: Optional[Dict[str, bool]] = None, **mics: bytes) -> Dict[str, Any]:
    """Seats of cameras that play nothing, with these microphones (and someone looking at those of ``looking``)."""
    looking = looking or {}
    return {
        name: arbiter.seat(
            name,
            RingMic(mic),
            lambda: False,
            lambda seconds: 0.0,
            (lambda name=name: looking[name]) if name in looking else None,
        )
        for name, mic in mics.items()
    }


class FakeConversation:
    """What carry_on needs of a session: whom it is with, everyone it was with, whether the pet's name was said,
    what was said, and hand_off()."""

    def __init__(self, audience: Audience, opened_because: str = "", transcript: Any = (), before: Any = ()):
        self.audience = audience
        self.audiences = [*before, audience]
        self.opened_because = opened_because
        self.transcript = list(transcript)
        self.handed_to = ""
        self.name_asked = 0

    def called_by_name(self) -> bool:
        self.name_asked += 1
        return self.opened_because == "name"

    def said(self) -> List[Any]:
        return list(self.transcript)

    def hand_off(self, to: str) -> None:
        self.handed_to = to


class HandoffTests(unittest.TestCase):
    def test_a_camera_that_hears_the_talking_cameras_voice_far_better_takes_it(self):
        self.assertEqual(HANDOFF_MARGIN_DB, 10.0)
        # The salon talks and still hears the person faintly (9.5 dB); in the kitchen they are near (23.5 dB).
        arbiter = VoiceArbiter(window_seconds=0.05)
        seats = seat_quiet(arbiter, salon=room(0.002, 0.006), kitchen=room(0.002, 0.03))
        self.assertIsNone(seats["salon"].hold())
        self.assertIsNone(arbiter.claim("kitchen", 1.0), "they walked over to the kitchen")
        self.assertEqual(sorted(arbiter.talking()), ["kitchen", "salon"])
        self.assertEqual(list(arbiter._taken["kitchen"]), ["salon"])
        seats["kitchen"].release()
        self.assertEqual(arbiter._taken, {}, "what it took goes with its conversation")
        # Someone looking at the salon still talks to it; a voice only a little louder in the kitchen too.
        arbiter = VoiceArbiter(window_seconds=0.05)
        seats = seat_quiet(arbiter, {"salon": True}, salon=room(0.002, 0.006), kitchen=room(0.002, 0.03))
        self.assertIsNone(seats["salon"].hold())
        self.assertEqual(arbiter.claim("kitchen", 1.0), "salon")
        arbiter = VoiceArbiter(window_seconds=0.05)
        seats = seat_quiet(arbiter, salon=room(0.002, 0.006), kitchen=room(0.002, 0.015))
        self.assertIsNone(seats["salon"].hold())
        self.assertEqual(arbiter.claim("kitchen", 1.0), "salon")

    def test_a_conversation_follows_its_person_to_another_camera_of_the_place(self):
        with temp_home():
            owner = enroll_owner("Jordi")
            member = save_person("Ana", "member", ["home"], [[0.0, 1.0] + [0.0] * (EMBEDDING_SIZE - 2)], here_now())
            said = [
                ("2026-11-21T20:00-05:00", "user", "me voy a la cocina"),
                ("2026-11-21T20:00-05:00", "assistant", "¡te sigo!"),
            ]

            def place() -> Tuple[VoiceArbiter, Dict[str, Any]]:
                arbiter = VoiceArbiter(window_seconds=0.05)
                return arbiter, seat_quiet(arbiter, salon=room(0.002, 0.002), kitchen=room(0.002, 0.002))

            def at(audience_of: Callable[[str], Audience], salon_by: str, kitchen_by: str) -> Tuple[FakeConversation, str]:
                arbiter, seats = place()
                salon = FakeConversation(audience_of("salon"), salon_by, said)
                self.assertEqual(seats["salon"].carry_on("salón", salon), "", "nothing to carry at the first camera")
                carried = seats["kitchen"].carry_on("cocina", FakeConversation(audience_of("kitchen"), kitchen_by))
                return salon, carried

            # The same enrolled person recognized at both cameras.
            salon, carried = at(lambda camera: Audience("home", camera, (owner,)), "looking", "looking")
            self.assertEqual(salon.handed_to, "cocina")
            self.assertIn("began a moment ago through the camera of the salón", carried)
            self.assertIn("They: me voy a la cocina\nYou: ¡te sigo!", carried)
            # Nobody recognized: the pet's name at the new camera moves it; a face alone does not.
            salon, carried = at(lambda camera: Audience("home", camera), "looking", "name")
            self.assertEqual(salon.handed_to, "cocina")
            salon, carried = at(lambda camera: Audience("home", camera), "looking", "looking")
            self.assertEqual((salon.handed_to, carried), ("", ""))
            # Someone else at the kitchen: two conversations.
            salon, carried = at(lambda camera: Audience("home", camera, (owner,) if camera == "salon" else (member,)), "", "name")
            self.assertEqual((salon.handed_to, carried), ("", ""))
            # Jordi's conversation never moves to someone the pet cannot tell is him, called by name or not.
            salon, carried = at(lambda camera: Audience("home", camera, (owner,) if camera == "salon" else ()), "", "name")
            self.assertEqual((salon.handed_to, carried), ("", ""))

    def test_the_voice_a_camera_took_moves_the_conversation_only_to_whom_may_hear_it(self):
        with temp_home():
            owner = enroll_owner("Jordi")
            for kitchen_audience, moves in (
                (Audience("home", "kitchen"), False),  # Jordi's lines stay his: nobody recognized here
                (Audience("home", "kitchen", (owner,), guests=1), False),
                (Audience("home", "kitchen", (owner,)), True),
            ):
                arbiter = VoiceArbiter(window_seconds=0.05)
                seats = seat_quiet(arbiter, salon=room(0.002, 0.006), kitchen=room(0.002, 0.03))
                self.assertIsNone(seats["salon"].hold())
                salon = FakeConversation(Audience("home", "salon", (owner,)), "", [("t", "user", "hola")])
                seats["salon"].carry_on("salón", salon)
                self.assertIsNone(arbiter.claim("kitchen", 1.0))
                carried = seats["kitchen"].carry_on("cocina", FakeConversation(kitchen_audience, "looking"))
                self.assertEqual(bool(salon.handed_to), moves)
                self.assertEqual("They: hola" in carried, moves)
            # Nobody recognized anywhere: the voice it took is the conversation's, with no name said.
            arbiter = VoiceArbiter(window_seconds=0.05)
            seats = seat_quiet(arbiter, salon=room(0.002, 0.006), kitchen=room(0.002, 0.03))
            self.assertIsNone(seats["salon"].hold())
            salon = FakeConversation(Audience("home", "salon"), "looking")
            seats["salon"].carry_on("salón", salon)
            self.assertIsNone(arbiter.claim("kitchen", 1.0))
            self.assertIn(
                "the camera of the salón",
                seats["kitchen"].carry_on("cocina", FakeConversation(Audience("home", "kitchen"), "looking")),
            )
            self.assertEqual(salon.handed_to, "cocina")
            self.assertEqual(list(arbiter._conversations), ["kitchen"])
            seats["kitchen"].release()
            self.assertEqual(arbiter._conversations, {})
            # Jordi talked at the salon and walked away; Ana calls the pet from the kitchen: his lines stay.
            member = save_person("Ana", "member", ["home"], [[0.0, 1.0] + [0.0] * (EMBEDDING_SIZE - 2)], here_now())
            arbiter = VoiceArbiter()
            seats = seat_quiet(arbiter, salon=b"", kitchen=b"")
            left = FakeConversation(
                Audience("home", "salon"), "", [("t", "user", "lo mío")], before=[Audience("home", "salon", (owner,))]
            )
            seats["salon"].carry_on("salón", left)
            self.assertEqual(
                seats["kitchen"].carry_on("cocina", FakeConversation(Audience("home", "kitchen", (member,)), "name")), ""
            )
            self.assertEqual(left.handed_to, "")

    def test_two_people_the_pet_recognizes_never_share_a_conversation_nor_does_one_with_several(self):
        with temp_home():
            owner = enroll_owner("Jordi")
            member = save_person("Ana", "member", ["home"], [[0.0, 1.0] + [0.0] * (EMBEDDING_SIZE - 2)], here_now())
            # Ana talks at the salon; the kitchen hears that voice far better but recognizes Jordi.
            arbiter = VoiceArbiter(window_seconds=0.05)
            seats = seat_quiet(arbiter, salon=room(0.002, 0.006), kitchen=room(0.002, 0.03))
            self.assertIsNone(seats["salon"].hold())
            ana = FakeConversation(Audience("home", "salon", (member,)), "", [("t", "user", "lo mío")])
            seats["salon"].carry_on("salón", ana)
            self.assertIsNone(arbiter.claim("kitchen", 1.0))
            self.assertEqual(seats["kitchen"].carry_on("cocina", FakeConversation(Audience("home", "kitchen", (owner,)))), "")
            self.assertEqual(ana.handed_to, "", "Ana's conversation goes on")
            # Jordi and Ana talked together at the salon: not a conversation nobody was recognized in.
            arbiter = VoiceArbiter()
            seats = seat_quiet(arbiter, salon=b"", kitchen=b"")
            both = FakeConversation(Audience("home", "salon", (owner, member)), "", [("t", "user", "lo nuestro")])
            seats["salon"].carry_on("salón", both)
            calling = FakeConversation(Audience("home", "kitchen"), "name")
            self.assertEqual(seats["kitchen"].carry_on("cocina", calling), "")
            self.assertEqual((both.handed_to, calling.name_asked), ("", 0))

    def test_a_voice_taken_from_a_conversation_never_moves_the_next_one_of_that_camera(self):
        with temp_home():
            arbiter = VoiceArbiter(window_seconds=0.05)
            seats = seat_quiet(arbiter, salon=room(0.002, 0.006), kitchen=room(0.002, 0.03))
            self.assertIsNone(seats["salon"].hold())
            seats["salon"].carry_on("salón", FakeConversation(Audience("home", "salon")))
            self.assertIsNone(arbiter.claim("kitchen", 1.0))
            # Before the kitchen's conversation opens, the salon's ends and someone else talks to the salon.
            seats["salon"].release()
            with arbiter._cond:
                arbiter._take_locked("salon")
            newer = FakeConversation(Audience("home", "salon"))
            seats["salon"].carry_on("salón", newer)
            self.assertEqual(seats["kitchen"].carry_on("cocina", FakeConversation(Audience("home", "kitchen"), "looking")), "")
            self.assertEqual(newer.handed_to, "")

    def test_the_name_is_asked_only_when_it_decides_and_only_one_anonymous_conversation_may_move(self):
        with temp_home():
            arbiter = VoiceArbiter()
            seats = seat_quiet(arbiter, salon=b"", kitchen=b"", bedroom=b"")
            looking = FakeConversation(Audience("home", "kitchen"), "looking")
            self.assertEqual(seats["kitchen"].carry_on("cocina", looking), "")
            self.assertEqual(looking.name_asked, 0, "no conversation elsewhere: nothing to decide")
            seats["kitchen"].release()
            salon = FakeConversation(Audience("home", "salon"))
            bedroom = FakeConversation(Audience("home", "bedroom"))
            seats["salon"].carry_on("salón", salon)
            seats["bedroom"].carry_on("dormitorio", bedroom)
            calling = FakeConversation(Audience("home", "kitchen"), "name")
            self.assertEqual(seats["kitchen"].carry_on("cocina", calling), "", "which of the two? neither")
            self.assertEqual((salon.handed_to, bedroom.handed_to), ("", ""))

    def test_what_a_moved_conversation_carries_is_bounded_newest_first(self):
        lines = [("t", "user" if index % 2 else "assistant", f"line {index} " + "x" * 100) for index in range(200)]
        text = carried_text("salón", lines)
        self.assertLess(len(text), CARRIED_CHARS + 600)
        self.assertIn("line 199", text)
        self.assertNotIn("line 0 ", text)
        self.assertLess(text.index("line 198"), text.index("line 199"), "oldest first")
        self.assertNotIn("What was said there", carried_text("salón", []))

    def test_the_conversation_that_moves_ends_without_a_goodbye_and_the_new_one_carries_on(self):
        import asyncio

        from opticnerve.realtime.session import RealtimeSession

        from .test_realtime import mic_item

        with temp_home():
            config = Config.load("")
            owner = enroll_owner("Jordi")
            arbiter = VoiceArbiter()
            seats = seat_quiet(arbiter, salon=b"", kitchen=b"")
            jordi = Audience("home", "", (owner,))

            async def talk(provider: FakeProvider) -> None:
                provider.emit(kind="transcript", role="user", text="me voy a la cocina")
                provider.emit(kind="transcript", role="assistant", text="¡te sigo!")
                provider.emit(kind="turn_complete", turn="t1")

            salon_out = FakeOut()
            salon_provider = FakeProvider(script=talk)
            salon = RealtimeSession(
                config,
                salon_provider,
                RecordingBody(config, time_scale=0),
                FakeMic([mic_item(0.1)], end=False),
                salon_out,
                gate="always",
                log=lambda line: None,
                audience=lambda: jordi,
                carry_on=lambda session: seats["salon"].carry_on("salón", session),
            )
            summaries: Dict[str, Any] = {}
            thread = threading.Thread(target=lambda: summaries.update(salon=asyncio.run(salon.run())))
            thread.start()
            self.assertTrue(wait_for(lambda: len(salon.transcript) == 2, 10))
            kitchen_provider = FakeProvider()
            kitchen = RealtimeSession(
                config,
                kitchen_provider,
                RecordingBody(config, time_scale=0),
                FakeMic([mic_item(0.1)]),
                FakeOut(),
                gate="always",
                log=lambda line: None,
                audience=lambda: jordi,
                carry_on=lambda session: seats["kitchen"].carry_on("cocina", session),
            )
            asyncio.run(asyncio.wait_for(kitchen.run(), 20))
            thread.join(10)
            self.assertFalse(thread.is_alive())
        self.assertIn("They: me voy a la cocina\nYou: ¡te sigo!", kitchen_provider.connected[0][0])
        self.assertEqual(summaries["salon"]["reason"], "handed_off")
        self.assertEqual(summaries["salon"]["handed_to"], "cocina")
        self.assertGreaterEqual(salon_out.cleared, 1, "the pet's voice stops at the salon")
        self.assertEqual(salon_out.mixed, [], "no goodbye sound")
        # A conversation that ended meanwhile (its loop is closed) has nothing left to end.
        salon.hand_off("dormitorio")
        salon.request_stop()

    def test_the_words_still_being_transcribed_move_too_but_not_a_line_whose_fact_was_forgotten(self):
        from opticnerve.realtime.session import RealtimeSession

        from .test_realtime import FakeAttention

        with temp_home():
            config = Config.load("")
            attention = FakeAttention(looking=True, named=True)
            session = RealtimeSession(
                config,
                FakeProvider(),
                RecordingBody(config, time_scale=0),
                FakeMic([]),
                FakeOut(),
                log=lambda line: None,
                attention=attention,
            )
            session.transcript = [
                ("t", "user", "apunta que me gusta el té"),
                ("t", "assistant", "apuntado"),
                ("t", "user", "olvídalo"),
            ]
            session.kept = [("jordi-1", 1, False)]
            session.forgotten = ["jordi-1"]
            session._transcripts["user"] = "  me voy a la   cocina "
            self.assertEqual(
                [(role, text) for _, role, text in session.said()],
                [("assistant", "apuntado"), ("user", "olvídalo"), ("user", "me voy a la cocina")],
            )
            # Someone looked at the camera while calling the pet by its name: the name is heard all the same.
            session.opened_because = "looking"
            session._opening_audio = [b"\x00\x01" * 80]
            self.assertTrue(session.called_by_name())
            self.assertEqual(attention.heard, [b"\x00\x01" * 80])
            session.opened_because = ""
            self.assertFalse(session.called_by_name(), "the pet opened it itself")


class TwoCamerasOneVoiceTests(unittest.TestCase):
    """The exit check of phase 5: two cameras of one place hear one voice; only one answers."""

    def test_only_the_camera_that_hears_best_answers(self):
        cameras = {"salon": {"host": "192.0.2.11", "place": "home"}, "kitchen": {"host": "192.0.2.12", "place": "home"}}
        with temp_home({**CAMERA_ENV, "OPTICNERVE_REALTIME_DAILY_MINUTES": "5"}) as home:
            (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
            arbiter = VoiceArbiter(window_seconds=0.1)
            quiet = [square(0.0005) for _ in range(50)]
            loud = {"salon": 0.1, "kitchen": 0.03}
            # One voice reaches both cameras at once. A thread that starts late on a busy machine must not
            # turn that into two voices, so the first claims of both cameras meet before the arbiter.
            same_voice = threading.Barrier(len(loud), timeout=20)

            def heard_at_once(seat: Any) -> Any:
                claim, first = seat.claim, [True]

                def together(seconds: float) -> Optional[str]:
                    if first[0]:
                        first[0] = False
                        same_voice.wait()
                    return claim(seconds)

                seat.claim = together
                return seat

            providers: Dict[str, FakeProvider] = {}
            records: Dict[str, List[Dict[str, Any]]] = {}
            loops: Dict[str, ConversationLoop] = {}
            mics: Dict[str, FakeMic] = {}
            for name, amplitude in loud.items():
                config = Config.load(name)
                chunks = quiet + [square(amplitude) for _ in range(40)]
                # The kitchen hears the rest of the voice at once, while the salon answers it: the salon's
                # conversation lasts until the kitchen heard it all (its audio ends only then).
                items = [(time.monotonic(), chunk, pcm16_rms(chunk)) for chunk in chunks]
                mic = mics[name] = FakeMic(items, end=name != "salon")
                ring = RingMic(b"".join(chunks))
                body = RecordingBody(config, time_scale=0)
                bus = FakeBus()
                bus.sample_rate = OUT_RATE
                voice = SharedVoice(bus, poll_seconds=0.01, decode=lambda path, rate: b"")
                self.addCleanup(voice.close)
                providers[name] = FakeProvider()
                records[name] = []
                loops[name] = ConversationLoop(
                    config,
                    engine=FakeEngine(),
                    body=body,
                    voice=voice,
                    mic=mic,
                    make_provider=lambda name=name: providers[name],
                    self_gate=lambda: None,
                    session_options={"daily_budget_minutes": 5.0, "idle_timeout": 20.0, "vision": VisionState("off")},
                    log=records[name].append,
                    seat=heard_at_once(arbiter.seat(name, ring, voice.speaking, voice.recent_level)),
                )
            for loop in loops.values():
                loop.start()
            with self.assertRaisesRegex(RuntimeError, "before anyone spoke"):
                loops["kitchen"].join(20)
            mics["salon"].queue.put(None)
            loops["salon"].join(20)
        self.assertEqual(len(providers["salon"].connected), 1)
        self.assertEqual(providers["kitchen"].connected, [], "the kitchen never opened a paid conversation")
        self.assertTrue(
            any(
                "this voice is for the camera 'salon' of this place" in record.get("message", "") for record in records["kitchen"]
            )
        )
        self.assertEqual(arbiter.talking(), [], "the salon's conversation ended and let the place go")

    def test_the_pet_opens_a_conversation_itself_only_while_no_other_camera_talks_and_not_on_their_sounds(self):
        with temp_home({"OPTICNERVE_REALTIME_DAILY_MINUTES": "5"}):
            config = Config.load("")
            arbiter = VoiceArbiter()
            speaking = {"kitchen": False}
            salon = arbiter.seat("salon", RingMic(b""), lambda: False, lambda seconds: 0.0)
            kitchen = arbiter.seat("kitchen", RingMic(b""), lambda: speaking["kitchen"], lambda seconds: 0.0)
            sessions: List[ScriptedSession] = []

            def factory(*args: Any, **options: Any) -> ScriptedSession:
                sessions.append(ScriptedSession(wait_for_stop, *args, **options))
                return sessions[-1]

            voice = SharedVoice(FakeBus(), poll_seconds=0.01, decode=lambda path, rate: b"")
            self.addCleanup(voice.close)
            loop = ConversationLoop(
                config,
                engine=FakeEngine(),
                body=object(),
                voice=voice,
                mic=object(),
                make_provider=object,
                self_gate=lambda: None,
                session_options={"daily_budget_minutes": 5.0, "idle_timeout": 20.0},
                log=lambda record: None,
                session_factory=factory,
                seat=salon,
            )
            loop.start()
            self.assertTrue(wait_for(lambda: loop._session is not None))
            self.assertEqual(sessions[0].options["claim"], salon.claim)
            self.assertIsNone(loop._input_gate())
            speaking["kitchen"] = True
            self.assertEqual(loop._input_gate(), "speaking_at:kitchen")
            self.assertIsNone(kitchen.hold())
            self.assertEqual(loop.call("hola"), "talking_elsewhere")
            self.assertEqual(sessions[0].opened, [])
            kitchen.release()
            self.assertEqual(loop.call("hola"), "opening")
            self.assertEqual(arbiter.talking(), ["salon"])
            loop.stop()
            loop.join(5)
            self.assertEqual(arbiter.talking(), [], "its session ended: the place is free again")


class FakeFrames:
    def __init__(self, frame: Any, age: float = 0.0):
        self.frame = frame
        self.age = age

    def latest(self, timeout: float = 2.0) -> Any:
        if self.frame is None:
            raise TimeoutError("no frame")
        return time.monotonic() - self.age, self.frame


class FakeView:
    def __init__(self, frame: Any, age: float = 0.0):
        self._frames = FakeFrames(frame, age)

    def frames(self) -> FakeFrames:
        return self._frames


@unittest.skipIf(cv2 is None, "needs the vision extra")
class MosaicTests(unittest.TestCase):
    def test_every_camera_of_the_place_in_one_picture_and_none_whose_images_are_off(self):
        red = np.zeros((360, 640, 3), np.uint8)
        red[:, :] = (0, 0, 255)
        green = np.zeros((180, 320, 3), np.uint8)
        green[:, :] = (0, 255, 0)
        hub = PlaceHub("home", lambda record: None, tag=True, learns=True)
        hub.show("salón", FakeView(red), VisionState("on-demand"), None)
        hub.show("cocina", FakeView(green, age=30.0), VisionState("on-demand"), None)
        hub.show("dormitorio", FakeView(red), VisionState("off"), None)
        hub.show("entrada", FakeView(None), VisionState("on-demand"), None)
        picture = cv2.imdecode(np.frombuffer(hub.mosaic(), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(picture.shape, (720, 1280, 3))

        def center(row: int, column: int) -> List[int]:
            return [int(value) for value in picture[row * 360 + 180, column * 640 + 320]]

        self.assertGreater(center(0, 0)[2], 200)  # the salon, red
        self.assertGreater(center(0, 1)[1], 200)  # the kitchen, green and scaled up to its tile
        self.assertLess(max(center(1, 0)), 30, "images are off in the bedroom")
        self.assertLess(max(center(1, 1)), 30, "no picture yet at the entrance")

    def test_images_turned_off_at_a_camera_while_the_mosaic_is_made_send_none(self):
        hub = PlaceHub("home", lambda record: None, tag=True, learns=True)
        bedroom = VisionState("on-demand")

        class TurnedOff(FakeView):
            def frames(self) -> FakeFrames:
                bedroom.set_enabled(False)  # someone in the bedroom says "no pictures" just now
                return super().frames()

        hub.show("salón", FakeView(np.zeros((360, 640, 3), np.uint8)), VisionState("on-demand"), None)
        hub.show("dormitorio", TurnedOff(np.zeros((360, 640, 3), np.uint8)), bedroom, None)
        with self.assertRaisesRegex(RuntimeError, "Image sharing changed"):
            hub.mosaic()

    def test_a_mosaic_needs_a_camera(self):
        with self.assertRaisesRegex(RuntimeError, "at least one camera"):
            mosaic_jpeg([])


class LookEverywhereTests(unittest.TestCase):
    def test_the_other_cameras_are_for_the_people_of_the_place_only(self):
        with temp_home() as home:
            (home / "cameras.json").write_text(json.dumps({"salon": {"place": "home", "room": "salón"}}), encoding="utf-8")
            config = Config.load("salon")
            self.assertEqual(config.room, "salón")
            owner = enroll_owner("Jordi")
            member = save_person("Ana", "member", ["home"], [[0.0, 1.0] + [0.0] * (EMBEDDING_SIZE - 2)], here_now())
            runner = ToolRunner(
                config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"), mosaic=lambda: b"JPEG"
            )
            with_owner = Audience("home", "salon", (owner,))
            runner.meet(lambda: with_owner, "talk-1", with_owner)
            outcome = runner.run("look_everywhere", {})
            self.assertTrue(outcome.result["ok"])
            self.assertEqual(outcome.image, b"JPEG")
            # The owner walked out of view: that is when the pet looks for them everywhere.
            runner.meet(lambda: Audience("home", "salon"), "talk-1", with_owner)
            self.assertTrue(runner.run("look_everywhere", {}).result["ok"])
            # Not by whoever of the house stayed in view when the owner walked away.
            runner.meet(lambda: Audience("home", "salon", (member,)), "talk-1", with_owner)
            self.assertIn("do not see your owner", runner.run("look_everywhere", {}).result["error"])
            runner.meet(lambda: Audience("home", "salon", (owner, member)), "talk-1", with_owner)
            self.assertTrue(runner.run("look_everywhere", {}).result["ok"])
            runner.meet(lambda: Audience("home", "salon", (owner,), guests=1), "talk-1", with_owner)
            refused = runner.run("look_everywhere", {})
            self.assertIn("not for them", refused.result["error"])
            self.assertIsNone(refused.image)
            runner.meet(lambda: Audience("home", "salon", (owner,), unclear=1), "talk-1", with_owner)
            self.assertIn("not for them", runner.run("look_everywhere", {}).result["error"])
            # Where the others of the house are is not a member's to see, nor anyone's the pet did not recognize.
            for opened_with in (
                Audience("home", "salon", (member,)),
                Audience("home", "salon"),
                Audience("home", "salon", (owner, member)),
            ):
                runner.meet(lambda: Audience("home", "salon"), "talk-2", opened_with)
                self.assertIn("Only your owner", runner.run("look_everywhere", {}).result["error"])
            alone = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut())
            self.assertIn("Unknown tool", alone.run("look_everywhere", {}).result["error"])
            self.assertIn("look_everywhere", [tool.name for tool in build_tools(config, True, mosaic=True)])
            self.assertNotIn("look_everywhere", [tool.name for tool in build_tools(config, True)])
            text = build_instructions(config, "on-demand", rooms=["cocina"])
            self.assertIn("You are the camera of the salón. This place has other cameras (cocina)", text)
            self.assertNotIn("look_everywhere", build_instructions(config, "on-demand"))

    def test_a_conversation_of_a_place_with_other_cameras_gets_look_everywhere_and_vision_off_refuses_it(self):
        import asyncio

        from opticnerve.realtime.session import RealtimeSession

        from .test_realtime import mic_item

        with temp_home({"OPTICNERVE_ROOM": "salón"}):
            config = Config.load("")
            provider = FakeProvider()
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config, time_scale=0),
                FakeMic([mic_item(0.1)]),
                FakeOut(),
                gate="always",
                vision=VisionState("on-demand"),
                log=lambda line: None,
                mosaic=lambda: b"JPEG",
                rooms=["cocina"],
            )
            asyncio.run(asyncio.wait_for(session.run(), 20))
            instructions, tools = provider.connected[0]
            self.assertIn("look_everywhere", tools)
            self.assertIn("You are the camera of the salón. This place has other cameras (cocina)", instructions)
            session.vision.mode = "off"
            self.assertIn("Vision is off", session._admit_tool("look_everywhere"))
            plain = FakeProvider()
            asyncio.run(
                asyncio.wait_for(
                    RealtimeSession(
                        config, plain, RecordingBody(config, time_scale=0), FakeMic([mic_item(0.1)]), FakeOut(), gate="always"
                    ).run(),
                    20,
                )
            )
            self.assertNotIn("look_everywhere", plain.connected[0][1], "a camera alone in its place")


def live_args(**values: Any) -> argparse.Namespace:
    base = {
        "place": None,
        "camera": None,
        "persona": None,
        "language": None,
        "speech": None,
        "video_source": None,
        "audio_source": None,
        "speaker_stream": None,
        "mute": False,
    }
    return argparse.Namespace(**{**base, **values})


class LivePlaceTests(unittest.TestCase):
    def test_live_place_runs_every_camera_of_the_place_and_never_loads_another_place(self):
        cameras = {
            "salon": {"host": "192.0.2.11", "place": "Home", "room": "salón"},
            "office": {"host": "192.0.2.12"},
            # Another place's broken profile: loading it would fail.
            "shed": {"host": "192.0.2.13", "place": "shed", "password": "never here"},
        }
        with temp_home(CAMERA_ENV) as home:
            (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
            config = Config.load("")
            self.assertEqual(config.room, "home", "the .env camera's room is its place by default")
            here = live_cameras(config, live_args(place="home"))
            self.assertEqual([(camera.camera_profile, camera.room) for camera in here], [("", "home"), ("salon", "salón")])
            self.assertEqual([camera.camera_profile for camera in live_cameras(config, live_args(place="office"))], ["office"])
            self.assertEqual(live_cameras(config, live_args()), [config])
            with self.assertRaisesRegex(ConfigError, "No camera is in the place 'garage'.*home, office, shed"):
                live_cameras(config, live_args(place="garage"))
            with self.assertRaisesRegex(ConfigError, "drop --camera"):
                live_cameras(config, live_args(place="home", camera="salon"))
            with self.assertRaisesRegex(ConfigError, "--video-source is one camera's"):
                live_cameras(config, live_args(place="home", video_source="loop-file:clip.mp4"))
            self.assertEqual(len(live_cameras(config, live_args(place="office", video_source="loop-file:clip.mp4"))), 1)
            spanish = live_cameras(config, live_args(place="home", language="es"))
            self.assertEqual({camera.language for camera in spanish}, {"es"})

    def test_a_profile_name_with_spaces_or_a_shared_source_is_refused(self):
        cameras = {"salon": {"host": "192.0.2.11", "place": "office"}, "salon ": {"host": "192.0.2.12", "place": "home"}}
        with temp_home() as home:
            (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "loads as 'salon' in the place 'office'"):
                live_cameras(Config.load(""), live_args(place="home"))
        cameras = {"salon": {"host": "192.0.2.11", "place": "home"}}
        with temp_home({**CAMERA_ENV, "OPTICNERVE_VIDEO_SOURCE": "rtsp://192.0.2.50/office"}) as home:
            (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_VIDEO_SOURCE .* would be every camera's"):
                live_cameras(Config.load(""), live_args(place="home"))

    def test_the_env_camera_without_a_host_is_not_a_camera_of_its_place(self):
        with temp_home() as home:
            (home / "cameras.json").write_text(json.dumps({"salon": {"host": "192.0.2.11", "place": "home"}}), encoding="utf-8")
            here = live_cameras(Config.load(""), live_args(place="home"))
            self.assertEqual([camera.camera_profile for camera in here], ["salon"])

    def test_a_room_is_a_short_name(self):
        with temp_home({"OPTICNERVE_ROOM": "x" * 41}):
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_ROOM must be a short name"):
                Config.load("")

    def test_records_of_a_place_name_their_camera(self):
        records: List[Dict[str, Any]] = []
        tagged = PlaceHub("home", records.append, tag=True, learns=False)
        tagged.log_for(ENV_CAMERA)({"type": "a"})
        tagged.log_for(None)({"type": "b"})
        PlaceHub("home", records.append, tag=False, learns=False).log_for("salon")({"type": "c"})
        self.assertEqual(records, [{"type": "a", "camera": ".env"}, {"type": "b"}, {"type": "c"}])


class StoppableEngine:
    def __init__(self) -> None:
        self.stopped = threading.Event()
        self.signal: Optional[str] = None

    def stop(self) -> None:
        self.stopped.set()

    def stop_from_signal(self, name: str) -> None:
        self.signal = name


class FakeCamera:
    """A LiveCamera that lives until its engine stops (the first one: for ``main_seconds``)."""

    made: List["FakeCamera"] = []
    failing: Optional[str] = None
    main_seconds = 5.0

    def __init__(self, config: Config, args: Any, hub: Any, mind_brain: Any, rooms: List[str]):
        from opticnerve.hub import camera_name

        self.name = camera_name(config)
        self.rooms = rooms
        self.engine = StoppableEngine()
        self.opened = False
        FakeCamera.made.append(self)

    def open(self, stack: Any) -> None:
        self.opened = True

    def run(self, duration: Optional[float]) -> Dict[str, Any]:
        if self.name == FakeCamera.failing:
            raise RuntimeError(f"the {self.name} camera lost its stream")
        wait = FakeCamera.main_seconds if self is FakeCamera.made[0] else 10.0
        self.engine.stopped.wait(wait)
        return {"reason": "stopped" if self.engine.stopped.is_set() else "duration"}


class FakeSleeper:
    def __init__(self, config: Config, brain: Any, language: str, log: Any):
        self.nights = 0
        self.started = self.stopped = self.joined = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def join(self, timeout: float) -> None:
        self.joined = True


class CameraThreadsTests(unittest.TestCase):
    def test_every_thread_of_a_camera_is_stopped_even_when_one_fails_and_none_that_never_started(self):
        from opticnerve.commands.live import LiveCamera

        calls: List[str] = []

        class Thread:
            def __init__(self, name: str, fail: bool = False):
                self.name, self.fail = name, fail

            def stop(self) -> None:
                calls.append(f"{self.name}.stop")

            def join(self, timeout: Optional[float] = None) -> None:
                calls.append(f"{self.name}.join")
                if self.fail:
                    raise RuntimeError(f"{self.name} failed")

        camera = object.__new__(LiveCamera)
        camera.mind, camera.keeper = Thread("mind"), Thread("keeper")
        error = camera._stop_threads(Thread("conversations", fail=True), mind_started=True)
        self.assertEqual(str(error), "conversations failed")
        self.assertEqual(calls, ["mind.stop", "conversations.stop", "conversations.join", "mind.join", "keeper.join"])
        calls.clear()
        self.assertIsNone(camera._stop_threads(None, mind_started=False), "the arrival failed: nothing had started")
        self.assertEqual(calls, ["mind.stop", "keeper.join"])


class BudgetAtTheGateTests(unittest.TestCase):
    def test_minutes_another_camera_used_up_while_this_one_waited_end_its_wait_without_a_failure(self):
        import asyncio

        from opticnerve.realtime import budget as usage
        from opticnerve.realtime.session import RealtimeSession

        from .test_realtime import mic_item

        with temp_home({"OPTICNERVE_REALTIME_DAILY_MINUTES": "5"}):
            config = Config.load("")
            usage.charge("2026-11-22", 5.0, new_session=True)
            days = iter(["2026-11-21", "2026-11-22"])  # the voice comes when today's minutes are gone
            provider = FakeProvider()
            quiet = [mic_item(0.0005) for _ in range(50)]
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config, time_scale=0),
                FakeMic(quiet + [mic_item(0.1) for _ in range(40)]),
                FakeOut(),
                gate="voice",
                daily_budget_minutes=5.0,
                today=lambda: next(days),
                log=lambda line: None,
            )
            summary = asyncio.run(asyncio.wait_for(session.run(), 20))
        self.assertEqual((summary["reason"], summary["connected"]), ("daily_budget", False))
        self.assertEqual(provider.connected, [])


class LivePlaceRunTests(unittest.TestCase):
    def run_place(self, failing: Optional[str], main_seconds: float) -> Any:
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from opticnerve.cli import build_parser
        from opticnerve.commands import live as live_command

        FakeCamera.made, FakeCamera.failing, FakeCamera.main_seconds = [], failing, main_seconds
        cameras = {
            "salon": {"host": "192.0.2.11", "place": "home", "room": "salón"},
            "kitchen": {"host": "192.0.2.12", "place": "home", "room": "cocina"},
        }
        with temp_home({**CAMERA_ENV, "GEMINI_API_KEY": "test-key"}) as home:
            (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
            args = build_parser().parse_args(["live", "--place", "home"])
            output = StringIO()
            with (
                patch.object(live_command, "LiveCamera", FakeCamera),
                patch("opticnerve.live.MemorySleeper", FakeSleeper),
                patch("opticnerve.realtime.require_websockets_connect"),
                redirect_stdout(output),
            ):
                try:
                    return live_command.cmd_live(Config.load(""), args), output.getvalue()
                except RuntimeError as exc:
                    return exc, output.getvalue()

    def test_a_place_lives_until_its_first_camera_stops_and_then_stops_them_all(self):
        code, output = self.run_place(failing=None, main_seconds=0.05)
        self.assertEqual(code, 0)
        self.assertEqual([camera.name for camera in FakeCamera.made], [".env", "salon", "kitchen"])
        self.assertTrue(all(camera.opened for camera in FakeCamera.made))
        self.assertEqual(FakeCamera.made[0].rooms, ["salón", "cocina"])
        self.assertTrue(all(camera.engine.stopped.is_set() for camera in FakeCamera.made[1:]))
        summary = json.loads(output.strip().splitlines()[-1])
        self.assertEqual((summary["type"], summary["place"], summary["cameras"]), ("place_summary", "home", 3))

    def test_limits_are_checked_before_any_camera_moves(self):
        from opticnerve.cli import build_parser
        from opticnerve.commands import live as live_command

        with temp_home(CAMERA_ENV):
            for flags, message in ((["--duration", "0"], "--duration must be > 0"), (["--idle-timeout", "0"], "idle timeout")):
                args = build_parser().parse_args(["live", *flags])
                with (
                    patch.object(live_command, "LiveCamera", side_effect=AssertionError("a camera was built")),
                    patch("opticnerve.realtime.require_websockets_connect"),
                ):
                    with self.assertRaisesRegex(ConfigError, message):
                        live_command.cmd_live(Config.load(""), args)

    def test_one_camera_that_fails_stops_the_whole_place_with_its_error(self):
        error, _ = self.run_place(failing="kitchen", main_seconds=10.0)
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("the kitchen camera lost its stream", str(error))
        self.assertTrue(all(camera.engine.stopped.is_set() for camera in FakeCamera.made))


if __name__ == "__main__":
    unittest.main()
