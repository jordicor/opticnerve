"""The owner's spoken PIN (pin.py): what is a PIN, its hash, the wrong tries, the tool and what is kept nowhere."""

import asyncio
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Optional, Tuple
from unittest.mock import patch

from opticnerve import cli, paths, pin, pinpad, secret_store
from opticnerve.body import RecordingBody
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.memory import Audience
from opticnerve.realtime import VisionState
from opticnerve.realtime import session as session_module
from opticnerve.realtime.session import RealtimeSession, unsaid_lines
from opticnerve.realtime.tools import ToolRunner, build_instructions, build_tools

from .helpers import CAMERA_ENV, enroll_owner, temp_home
from .test_realtime import FakeContinuousProvider, FakeMic, FakeOut, FakeProvider, end_after, mic_item

NOW = datetime(2026, 11, 22, 21, 0, tzinfo=timezone.utc)
# A quick hash for tests (the real one takes PBKDF2's ITERATIONS).
QUICK = 1000


def set_quick_pin(value: str = "4721") -> str:
    hashed = pin.hash_pin(value, iterations=QUICK)
    secret_store.save(pin.PIN_SECRET, hashed)
    return hashed


class SpokenPinTests(unittest.TestCase):
    def test_a_pin_is_four_to_eight_ascii_digits_however_it_was_said(self):
        for said in ("4721", "4 7 2 1", "47-21", "cuatro siete dos uno", "cuatro, siete, dos y uno", "four seven two one"):
            self.assertEqual(pin.parse_pin(said), "4721", said)
        for wrong in ("472", "123456789", "abcd", "4721 por favor", "", "47 21 hola 3", None, 4721, "٤٧٢١"):
            with self.assertRaisesRegex(ConfigError, "^A PIN is 4 to 8 digits, and nothing else$"):
                pin.parse_pin(wrong)

    def test_a_pin_said_in_a_line_is_found_and_long_numbers_are_hidden_in_a_log(self):
        self.assertTrue(pin.mentions("Mi PIN es 4 7 2 1, ¿vale?", ["4721"]))
        self.assertTrue(pin.mentions("es cuatro, siete, dos y uno", ["4721"]))
        self.assertFalse(pin.mentions("son las 3 y llegan 2 amigos", ["4721"]))
        self.assertFalse(pin.mentions("4721", []))
        self.assertTrue(pin.long_number("llama al 4 7 2 1"))
        self.assertFalse(pin.long_number("adoptamos un gato"))
        self.assertEqual(pin.masked("mi PIN es 4 7 2 1 y son las 3"), "mi PIN es •••• y son las 3")
        self.assertEqual(pin.masked("cuatro y siete, dos, uno"), "••••")
        self.assertEqual(pin.masked("dosis de 20 mg"), "dosis de 20 mg")


class PinHashTests(unittest.TestCase):
    def test_only_a_salted_hash_is_kept_and_anything_else_fails_where_it_is_read(self):
        stored = pin.hash_pin("4721", iterations=QUICK)
        self.assertNotIn("4721", stored)
        self.assertNotEqual(stored, pin.hash_pin("4721", iterations=QUICK), "a new salt each time")
        self.assertTrue(pin.matches("4721", stored))
        self.assertFalse(pin.matches("4722", stored))
        self.assertEqual(pin.checked_hash(""), "")
        prefix, cost, salt, digest = stored.split("$")
        for broken in ("4721", f"{prefix}${cost}$$", f"{prefix}$1${salt}${digest}", f"{prefix}${cost}${salt}${digest[:8]}"):
            with self.assertRaisesRegex(
                ConfigError, "OPTICNERVE_OWNER_PIN is not a PIN hash. Set the PIN with: opticnerve pin set"
            ):
                pin.checked_hash(broken)
        with temp_home(CAMERA_ENV):
            secret_store.save(pin.PIN_SECRET, "4721")  # what 'secrets set' would have kept, before it refused to
            Config.load()  # nothing else reads it
            with self.assertRaisesRegex(ConfigError, "is not a PIN hash"):
                pin.current()

    def test_the_pin_command_keeps_the_hash_and_the_secrets_command_leaves_it_alone(self):
        self.assertEqual(pin.ITERATIONS, 600_000)
        orig_hash = pin.hash_pin
        with (
            temp_home(CAMERA_ENV) as home,
            patch.object(pin, "hash_pin", lambda value, iterations=QUICK: orig_hash(value, iterations=iterations)),
            patch("opticnerve.commands.pin.print_json") as output,
        ):
            (home / "pin.txt").write_text("4721\n", encoding="utf-8")
            self.assertEqual(cli.main(["pin", "set", "--file", str(home / "pin.txt")]), 0)
            self.assertEqual(output.call_args.args[0], {"pin": "set", "store": "file"})
            env = paths.env_file().read_text(encoding="utf-8")
            self.assertIn(f"OPTICNERVE_OWNER_PIN='pbkdf2_sha256${QUICK}$", env)
            self.assertNotIn("=4721", env)
            self.assertTrue(pin.matches("4721", pin.current()))
            self.assertEqual(cli.main(["pin", "status"]), 0)
            self.assertEqual(
                output.call_args.args[0], {"set": True, "store": "file", "failures": 0, "locked": False, "paused_until": None}
            )
            with patch("sys.stderr"):
                for wrong in ("47a1", "٤٧٢١"):
                    (home / "pin.txt").write_text(wrong + "\n", encoding="utf-8")
                    self.assertNotEqual(cli.main(["pin", "set", "--file", str(home / "pin.txt")]), 0)
                self.assertNotEqual(cli.main(["pin", "clear"]), 0, "removing it needs --yes")
                for action in ("set", "delete"):
                    self.assertNotEqual(cli.main(["secrets", action, "OPTICNERVE_OWNER_PIN"]), 0, f"secrets {action}")
            self.assertTrue(pin.matches("4721", pin.current()))
            self.assertEqual(cli.main(["pin", "clear", "--yes"]), 0)
            self.assertEqual(output.call_args.args[0], {"pin": "cleared", "store": "file"})
            self.assertEqual(pin.current(), "")


class WrongTriesTests(unittest.TestCase):
    def test_three_wrong_tries_pause_it_six_lock_it_and_the_right_one_resets_them(self):
        with temp_home(CAMERA_ENV):
            stored = set_quick_pin()
            self.assertEqual([pin.verify("1111", NOW)["result"] for _ in range(2)], ["wrong", "wrong"])
            self.assertEqual(pin.verify("4721", NOW), {"result": "accepted", "hash": stored})
            self.assertEqual(pin.status(NOW)["failures"], 0, "the right PIN forgets the wrong tries")
            self.assertEqual(pin.verify("1111", NOW), {"result": "wrong", "tries_left": 2, "then": "pause"})
            self.assertEqual(pin.verify("2222", NOW), {"result": "wrong", "tries_left": 1, "then": "pause"})
            self.assertEqual(pin.verify("3333", NOW), {"result": "paused", "minutes_left": 15})
            # Paused: even the right PIN waits, and nothing more is counted.
            self.assertEqual(pin.verify("4721", NOW + timedelta(minutes=5)), {"result": "paused", "minutes_left": 10})
            later = NOW + timedelta(minutes=16)
            self.assertIsNone(pin.status(later)["paused_until"])
            self.assertEqual(pin.verify("1111", later), {"result": "wrong", "tries_left": 2, "then": "lock"})
            self.assertEqual(pin.verify("1111", later), {"result": "wrong", "tries_left": 1, "then": "lock"})
            self.assertEqual(pin.verify("1111", later), {"result": "locked"})
            self.assertEqual(pin.verify("4721", later + timedelta(days=1)), {"result": "locked"})
            self.assertTrue(pin.status(later)["locked"])
            pin.unlock()
            self.assertEqual(pin.verify("4721", later)["result"], "accepted")
            with self.assertRaisesRegex(ConfigError, "4 to 8 digits"):
                pin.verify("no lo sé", later)
            self.assertEqual(pin.status(later)["failures"], 0, "what is not a PIN is not a wrong try")
            # A new PIN starts the count again; the old one no longer opens anything.
            pin.verify("1111", later)
            orig_hash = pin.hash_pin
            with patch.object(pin, "hash_pin", lambda value, iterations=QUICK: orig_hash(value, iterations=iterations)):
                pin.set_pin("8642")
            self.assertEqual(pin.status(later)["failures"], 0)
            self.assertEqual(pin.verify("4721", later)["result"], "wrong")
            pin.state_file().write_text('{"failures": 1, "paused_until": "2026-11-22T21:00:00"}', encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "Invalid PIN state .* pin unlock"):
                pin.status(later)
            pin.clear_pin()
            with self.assertRaisesRegex(ConfigError, "No PIN is set"):
                pin.verify("4721", later)


class FakeElsewhere:
    places = {"oficina": ["oficina"]}

    def __init__(self) -> None:
        self.looks: List[Tuple[str, Optional[str], Any]] = []

    def look(self, place: str, room: Optional[str], turn: Any, dry_run: bool = False) -> Tuple[bytes, dict]:
        self.looks.append((place, room, turn))
        return b"JPEG", {"place": place}


class PinToolTests(unittest.TestCase):
    def runner(self, config: Config, elsewhere: FakeElsewhere) -> ToolRunner:
        return ToolRunner(
            config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"), elsewhere=elsewhere
        )

    def test_another_place_needs_the_pin_accepted_in_this_conversation_for_the_pin_set_now(self):
        with temp_home(CAMERA_ENV):
            config = Config.load()
            owner = enroll_owner("Jordi")
            elsewhere = FakeElsewhere()
            runner = self.runner(config, elsewhere)
            with_owner = Audience("home", "", (owner,))
            runner.meet(lambda: with_owner, "talk-1", with_owner)
            self.assertTrue(runner.run("look_at_place", {"place": "oficina"}).result["ok"], "no PIN: the face opens it")
            # A PIN set while the pet runs counts at once.
            set_quick_pin()
            refused = runner.run("look_at_place", {"place": "oficina"})
            self.assertIn("protects what the cameras of another place see with a PIN", refused.result["error"])
            self.assertTrue(refused.result["pin_needed"])
            self.assertEqual(len(elsewhere.looks), 1)
            wrong = runner.run("verify_pin", {"pin": "1111"})
            self.assertEqual(wrong.result["error"], "That PIN is not right: 2 more tries before a pause")
            self.assertEqual(runner.run("verify_pin", {"pin": 4721}).result["error"], "A PIN is 4 to 8 digits, and nothing else")
            right = runner.run("verify_pin", {"pin": "4721"})
            self.assertTrue(right.result["ok"])
            self.assertNotIn("4721", str(right.result))
            self.assertTrue(runner.run("look_at_place", {"place": "oficina"}).result["ok"])
            # A new PIN: the old acceptance opens nothing; a new conversation asks again.
            set_quick_pin("8642")
            self.assertTrue(runner.run("look_at_place", {"place": "oficina"}).result["pin_needed"])
            self.assertTrue(runner.run("verify_pin", {"pin": "8642"}).result["ok"])
            runner.meet(lambda: with_owner, "talk-2", with_owner)
            self.assertTrue(runner.run("look_at_place", {"place": "oficina"}).result["pin_needed"])
            # A stranger in view, or a conversation not opened with the owner: no try at all, none counted.
            failures = pin.status()["failures"]
            runner.meet(lambda: Audience("home", "", (owner,), guests=1), "talk-2", with_owner)
            self.assertIn("not for them", runner.run("verify_pin", {"pin": "9999"}).result["error"])
            runner.meet(lambda: Audience("home", ""), "talk-3", Audience("home", ""))
            self.assertIn("Only your owner", runner.run("verify_pin", {"pin": "9999"}).result["error"])
            self.assertEqual(pin.status()["failures"], failures)

    def test_the_tool_and_its_words_come_only_with_a_pin_and_something_it_protects(self):
        with temp_home(CAMERA_ENV):
            config = Config.load()
        places = FakeElsewhere.places
        self.assertIn("verify_pin", [tool.name for tool in build_tools(config, True, places=places, pin_set=True)])
        self.assertNotIn("verify_pin", [tool.name for tool in build_tools(config, True, pin_set=True)])
        self.assertNotIn("verify_pin", [tool.name for tool in build_tools(config, True, places=places)])
        text = build_instructions(config, "on-demand", places=places, pin_set=True)
        self.assertIn("protects look_at_place with a spoken PIN", text)
        self.assertIn("Do not ask for it yourself: call the tool", text)
        self.assertNotIn("PIN", build_instructions(config, "on-demand", places=places))


class PinConversationTests(unittest.TestCase):
    """A whole conversation: the PIN is asked for, said and checked, and kept nowhere."""

    def setUp(self):
        self.enterContext(patch.object(session_module, "END_GRACE_SECONDS", 0.0))
        self.enterContext(patch.object(session_module, "PUMP_POLL_SECONDS", 0.01))
        self.enterContext(patch.object(session_module, "TICK_SECONDS", 0.01))
        self.enterContext(patch.object(session_module, "TRANSCRIPT_WAIT_SECONDS", 0.1))

    def converse(
        self, steps: Any, pin_pad: Any = None, *, provider_type=FakeProvider, attention=None, mic=None
    ) -> Tuple[RealtimeSession, FakeProvider, List[str], FakeElsewhere]:
        logs: List[str] = []
        elsewhere = FakeElsewhere()
        provider = provider_type(script=end_after(steps))
        config = Config.load("")
        owner = enroll_owner("Jordi")
        session = RealtimeSession(
            config,
            provider,
            RecordingBody(config, time_scale=0),
            mic or FakeMic([mic_item(0.1)], end=False),
            FakeOut(),
            gate="always",
            vision=VisionState("on-demand"),
            log=logs.append,
            audience=lambda: Audience("home", "", (owner,)),
            elsewhere=elsewhere,
            pin_pad=pin_pad,
            attention=attention,
        )
        summary = asyncio.run(asyncio.wait_for(session.run(), 20))
        logs.append(str(summary))
        return session, provider, logs, elsewhere

    def test_the_pin_must_have_just_been_said_and_is_kept_nowhere(self):
        async def talk(provider: FakeProvider) -> None:
            async def call(name: str, args: Any) -> None:
                count = len(provider.results) + 1
                provider.emit(kind="tool_call", call_id=str(count), name=name, args=args)
                await provider.wait_results(count)

            provider.emit(kind="transcript", role="user", text="Mochi, mira la oficina")
            await call("look_at_place", {"place": "oficina"})
            provider.emit(kind="transcript", role="assistant", text="Claro, dime tu PIN")
            provider.emit(kind="interaction_active")
            provider.emit(kind="speech_started")
            provider.emit(kind="transcript", role="user", text="cuatro siete dos uno")
            await call("verify_pin", {"pin": "9999"})  # not what was said: no try
            await call("verify_pin", {"pin": "4721"})
            await call("verify_pin", {"pin": "4721"})  # the same words again: one try each time
            await call("remember", {"text": "El PIN de Jordi es 4 7 2 1", "about": "person"})
            await call("look_at_place", {"place": "oficina"})
            provider.emit(kind="transcript", role="assistant", text="Ya miro la oficina, no hay nadie")
            provider.emit(kind="turn_complete")

        with temp_home(CAMERA_ENV):
            set_quick_pin()
            session, provider, logs, elsewhere = self.converse(talk)
            failures = pin.status()["failures"]
        results = [(name, result.get("ok"), result.get("error", "")) for _, name, result, _ in provider.results]
        self.assertEqual(results[0][:2], ("look_at_place", False))
        self.assertIn("not in what your owner has just said", results[1][2])
        self.assertEqual(results[2][:2], ("verify_pin", True))
        self.assertIn("One try each time", results[3][2])
        self.assertIn("never kept nor sent anywhere", results[4][2])
        self.assertEqual(results[5][:2], ("look_at_place", True))
        self.assertEqual((len(elsewhere.looks), failures), (1, 0))
        said = [text for _, _, text in session.said()]
        self.assertEqual(said, ["Mochi, mira la oficina", "Claro, dime tu PIN", "Ya miro la oficina, no hay nadie"])
        written = "\n".join(logs)
        self.assertNotIn("4721", written)
        self.assertNotIn("cuatro siete", written)
        self.assertIn("(not shown: the answer to a PIN request)", written)
        self.assertIn("'pin': '••••'", written)

    def test_the_owner_may_type_the_pin_on_the_keypad_and_the_model_only_hears_how_it_went(self):
        async def talk(provider: FakeProvider) -> None:
            async def call(name: str, args: Any) -> None:
                count = len(provider.results) + 1
                provider.emit(kind="tool_call", call_id=str(count), name=name, args=args)
                await provider.wait_results(count)

            provider.emit(kind="transcript", role="user", text="mira la oficina")
            await call("look_at_place", {"place": "oficina"})
            provider.emit(kind="transcript", role="assistant", text="¿Me lo dices o lo tecleas?")
            provider.emit(kind="turn_complete")
            provider.emit(kind="transcript", role="user", text="lo tecleo")
            await call("pin_pad", {"pin": 4721})  # whatever it is given is not kept
            provider.emit(kind="turn_complete")
            # The owner says the digits aloud while typing them.
            provider.emit(kind="transcript", role="user", text="cuatro, siete, dos y uno")
            pad = FakePad.made[-1]
            self.assertEqual(await asyncio.to_thread(pad.check, "1111"), {"result": "wrong", "tries_left": 2, "then": "pause"})
            self.assertEqual(await asyncio.to_thread(pad.check, "4721"), {"result": "accepted"})
            while len(provider.texts) < 2:
                await asyncio.sleep(0.01)
            await call("look_at_place", {"place": "oficina"})

        FakePad.made.clear()
        with temp_home(CAMERA_ENV):
            set_quick_pin()
            session, provider, logs, elsewhere = self.converse(talk, pin_pad=FakePad)
        instructions, tools = provider.connected[0]
        self.assertIn("pin_pad", tools)
        self.assertIn("open the keypad with pin_pad", instructions)
        self.assertIn("or open the keypad with pin_pad", provider.results[0][2]["error"])
        self.assertTrue(provider.results[1][2]["ok"])
        pad = FakePad.made[-1]
        self.assertEqual((pad.language, pad.title, pad.purpose, pad.room), ("en", "Mochi · PIN", "conversation", "home"))
        self.assertEqual((pad.opened, pad.closed), (1, 1))
        said = [text for _, _, text in session.said()]
        self.assertNotIn("cuatro, siete, dos y uno", said, "said while typed: kept nowhere either")
        self.assertIn("is wrong: 2 more tries before a pause", provider.texts[0])
        self.assertTrue(provider.texts[1].startswith("[Your owner typed their PIN on the keypad and it is right"))
        self.assertTrue(provider.results[-1][2]["ok"])
        self.assertEqual(len(elsewhere.looks), 1)
        self.assertNotIn("4721", "\n".join(logs + provider.texts))
        self.assertIn("'name': 'pin_pad', 'args': {}", "\n".join(logs))

    def test_a_pin_set_while_the_pet_waited_counts_when_the_conversation_connects(self):
        async def ask(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="1", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(1)

        with temp_home(CAMERA_ENV):
            with patch.object(pin, "current", side_effect=["", pin.hash_pin("4721", iterations=QUICK)] * 10):
                # Read once by live when it started (none yet), then when the conversation connects.
                self.assertEqual(pin.current(), "")
                _, provider, _, _ = self.converse(ask)
        self.assertIn("verify_pin", provider.connected[0][1])

    async def speak(self, provider, mic, *, immediate=False):
        count = len(provider.audio)
        # The previous answer already ended with a pause. Repeat immediately.
        items = list(provider.reply_audio())[1 if count or immediate else 0 :]
        for item in items:
            mic.queue.put(item)
        while len(provider.audio) < count + len(items):
            await asyncio.sleep(0.01)

    def test_duplex_keeps_late_pin_fragments_private_with_or_without_verification(self):
        from opticnerve.live import Attention

        async def talk(provider):
            provider.caption("request", "Show the office")
            provider.emit(kind="tool_call", call_id="ask", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(1)
            await self.speak(provider, mic)
            provider.caption("late", "camera")
            provider.emit(kind="interaction_idle")
            if earlier:
                provider.caption("clarification", "Which camera?")
                provider.emit(kind="tool_call", call_id="mismatch", name="verify_pin", args={"pin": "9999"})
                await provider.wait_results(2)
                await self.speak(provider, mic)
                # The correct check precedes the captions. The earlier clarification is public.
                provider.emit(kind="tool_call", call_id="check", name="verify_pin", args={"pin": "4721"})
                await provider.wait_results(3)
            provider.caption("first", "four seven")
            await self.speak(provider, mic)
            provider.caption("later", "What's the weather?")
            provider.caption("second", "two one")
            if earlier:
                # The first answer disagreed with the model and was never tried.
                provider.caption("earlier", earlier)
                provider.caption("earlier-a", earlier[:2])
                provider.caption("earlier-b", earlier[2:])
                provider.caption("number", "It's 32 degrees outside")

        for first, repeat, earlier in (
            (None, None, None),
            ("6530", "four seven two one", "6530"),
            ("veintitrés cuarenta", "4721", "2340"),
            ("Un momento, 4721", "One second, 4721", "4721"),
        ):
            with self.subTest(first=first), temp_home(CAMERA_ENV):
                set_quick_pin()
                mic = FakeMic([], end=False)
                answers = iter((first, repeat))
                attention = Attention(None, "Mochi", lambda pcm, rate: next(answers))
                session, provider, logs, _ = self.converse(
                    talk, provider_type=FakeContinuousProvider, attention=attention, mic=mic
                )
                self.assertIn("verify_pin", provider.connected[0][1])
                expected = ["Show the office", "What's the weather?"]
                if earlier:
                    self.assertIn("not in what your owner", provider.results[1][2]["error"])
                    self.assertTrue(provider.results[2][2]["ok"])
                    self.assertNotIn("1", session.pins_tried)
                    expected.insert(1, "Which camera?")
                    if first == "6530":
                        expected.append("It's 32 degrees outside")
                    for text in (earlier, earlier[:2], earlier[2:]):
                        self.assertNotIn(f"you: {text}", logs)
                self.assertEqual([line[2] for line in session.said()], expected)
                dropped = unsaid_lines(session.transcript, pin_asks=session.pin_asks, pins_tried=session.pins_tried)
                self.assertEqual([line[2] for i, line in enumerate(session.transcript) if i not in dropped], expected)
                self.assertNotIn("four seven", "\n".join(logs))
                self.assertNotIn("two one", "\n".join(logs))

    def test_duplex_paused_pin_closes_the_spoken_challenge(self):
        from opticnerve.live import Attention

        async def talk(provider):
            provider.emit(kind="tool_call", call_id="ask", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(1)
            await self.speak(provider, mic)
            for count in (2, 3):
                provider.emit(kind="tool_call", call_id=str(count), name="verify_pin", args={"pin": "1111"})
                await provider.wait_results(count)

        with temp_home(CAMERA_ENV), patch.object(session_module, "RETRY_FIRST_SECONDS", 0):
            set_quick_pin()
            pin.verify("1111")
            pin.verify("1111")
            mic = FakeMic([], end=False)
            attention = Attention(None, "Mochi", lambda pcm, rate: "1111")
            _, provider, _, _ = self.converse(talk, provider_type=FakeContinuousProvider, attention=attention, mic=mic)
            self.assertIn("Too many wrong PINs", provider.results[1][2]["error"])
            self.assertIn("No active PIN challenge", provider.results[2][2]["error"])
            self.assertEqual(pin.status()["failures"], 3)

    def test_duplex_keypad_returns_once_without_sending_the_pin_or_a_text_turn(self):
        from opticnerve.live import Attention

        class Pad(FakePad):
            def wait(self):
                self.results = [self.check(digits)["result"] for digits in ("9999", "4721")] if accept else []

        async def talk(provider):
            provider.emit(kind="tool_call", call_id="ask", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(1)
            if spoken:
                await self.speak(provider, mic, immediate=spoken == "immediate")
            provider.emit(kind="tool_call", call_id="pad", name="pin_pad", args={})
            await provider.wait_results(2)
            if spoken:
                provider.caption("late", "camera")
            provider.caption("later", "Tell me the news")
            if spoken:
                provider.caption("unchecked", "65")
                provider.caption("unchecked-end", "30")

        for accept, spoken in ((False, None), (True, None), (True, "after pause"), (True, "immediate")):
            with self.subTest(accept=accept, spoken=spoken), temp_home(CAMERA_ENV):
                set_quick_pin()
                mic = FakeMic([], end=False)
                attention = Attention(None, "Mochi", lambda pcm, rate: self.fail("Unexpected STT")) if spoken else None
                session, provider, logs, _ = self.converse(
                    talk, Pad, provider_type=FakeContinuousProvider, attention=attention, mic=mic
                )
                self.assertEqual("verify_pin" in provider.connected[0][1], bool(spoken))
                self.assertIn("pin_pad", provider.results[0][2]["error"])
                self.assertEqual(provider.results[1][2]["ok"], accept)
                self.assertEqual([line[2] for line in session.said()], ["Tell me the news"])
                self.assertEqual(provider.texts, [])
                self.assertNotIn("4721", str((provider.results, logs)))
                self.assertNotIn("you: 65", "\n".join(logs))
                self.assertNotIn("you: 30", "\n".join(logs))

    def test_gemini_rechecks_remote_access_after_waiting_for_an_image_slot(self):
        from contextlib import nullcontext

        class Pad(FakePad):
            def wait(self):
                self.results = [self.check("4721")["result"]]

        async def talk(provider):
            def image_slot():
                set_quick_pin("8642")  # The owner changes the PIN while the captured JPEG waits.
                return nullcontext(provider.send_image)

            provider.image_slot = image_slot
            provider.emit(kind="tool_call", call_id="pad", name="pin_pad", args={})
            await provider.wait_results(1)
            if not isinstance(provider, FakeContinuousProvider):
                await asyncio.to_thread(FakePad.made[-1].wait)
            provider.emit(kind="tool_call", call_id="look", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(2)

        for provider_type in (FakeProvider, FakeContinuousProvider):
            with self.subTest(provider=provider_type), temp_home(CAMERA_ENV):
                set_quick_pin()
                _, provider, _, elsewhere = self.converse(talk, Pad, provider_type=provider_type)
                self.assertEqual(len(elsewhere.looks), 1)
                self.assertIn("PIN changed", provider.results[1][2]["error"])
                self.assertEqual(provider.images, [])

    def test_a_pin_said_just_before_the_conversation_ends_is_kept_nowhere_either(self):
        async def talk(provider: FakeProvider) -> None:
            provider.emit(kind="speech_started")
            if before:
                provider.emit(kind="transcript", role="user", text=before)
            provider.emit(kind="interaction_active")
            provider.emit(kind="tool_call", call_id="1", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(1)
            provider.emit(kind="transcript", role="assistant", text="dime tu PIN")
            provider.emit(kind="interaction_active")
            if late:
                # Some or all of the original request arrives after the PIN prompt.
                provider.emit(kind="transcript", role="user", text=late)
                provider.emit(kind="speech_started")
            # In the first case the speech start was missing. No verify_pin follows in any case.
            provider.emit(kind="transcript", role="user", text="cuatro siete dos uno")
            provider.emit(kind="turn_complete")

        for before, late in (("mira la oficina", ""), ("", "mira la oficina"), ("mira", " la oficina")):
            with self.subTest(late=late), temp_home(CAMERA_ENV):
                set_quick_pin()
                session, _, logs, _ = self.converse(talk)
                # Both camera handoff and conversation memory must omit ambiguous text and the PIN.
                expected = ([before] if before else []) + ["dime tu PIN"]
                self.assertEqual([text for _, _, text in session.said()], expected)
                dropped = unsaid_lines(session.transcript, pin_asks=session.pin_asks)
                self.assertEqual([line[2] for i, line in enumerate(session.transcript) if i not in dropped], expected)
                self.assertNotIn("cuatro siete", "\n".join(logs))


class UnsaidLinesTests(unittest.TestCase):
    def test_every_line_that_said_a_pin_right_or_wrong_is_kept_nowhere(self):
        at = "2026-11-22T16:00-05:00"
        lines = [
            (at, "user", "Mochi, mira la oficina"),
            (at, "assistant", "Claro, dime tu PIN"),
            (at, "user", "cuatro siete dos uno"),  # its check came right after it
            (at, "assistant", "Perfecto"),
            (at, "user", "y la de mi madre, PIN 1 1 1 2"),
            (at, "user", "llegaremos a las 3"),
        ]
        self.assertEqual(unsaid_lines(lines, pin_asks=[(3, False)], pins_tried=["4721", "1112"]), {2, 4})
        self.assertEqual(unsaid_lines(lines, pin_asks=[(2, True)]), {2}, "the answer to a request, before any check")
        self.assertEqual(unsaid_lines(lines), set())


class FakePad:
    """Stands in for pinpad.PinPad in a conversation: the test types on it by calling ``check``."""

    made: List["FakePad"] = []

    def __init__(self, check: Any, *, language: str, title: str, purpose: str, room: str) -> None:
        self.check, self.language, self.title, self.purpose, self.room = check, language, title, purpose, room
        self.opened = self.closed = 0
        FakePad.made.append(self)

    @property
    def showing(self) -> bool:
        return self.opened > self.closed

    def open(self) -> None:
        self.opened += 1

    def close(self) -> None:
        self.closed += 1


# Plays the keypad window: three tries, then what the bridge answered, into the file named by its argument.
WINDOW = """
import json, sys
print(json.dumps({"ready": True}), flush=True)
replies = []
for typed in ("1111", "4 7", "4721"):
    print(json.dumps({"pin": typed}), flush=True)
    replies.append(json.loads(sys.stdin.readline()))
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(replies))
"""


class PinPadTests(unittest.TestCase):
    def test_each_pin_typed_on_the_window_is_checked_and_its_answer_never_carries_the_hash(self):
        checked: List[str] = []

        def check(digits: str) -> dict:
            checked.append(digits)
            if digits == "4721":
                return {"result": "accepted", "hash": "pbkdf2_sha256$..."}
            return {"result": "wrong", "tries_left": 2, "then": "pause"}

        with tempfile.TemporaryDirectory() as folder:
            window, answers = Path(folder) / "window.py", Path(folder) / "answers.json"
            window.write_text(WINDOW, encoding="utf-8")
            pad = pinpad.PinPad(check, command=[sys.executable, "-I", str(window), str(answers)])
            pad.open()
            pad.wait(20)
            pad.close()
            replies = json.loads(answers.read_text(encoding="utf-8"))
        self.assertEqual(checked, ["1111", "4721"], "what is not a PIN is never checked")
        self.assertEqual(pad.results, ["wrong", "invalid", "accepted"])
        self.assertEqual(replies[1], {"result": "invalid"})
        self.assertEqual(replies[2], {"result": "accepted"})
        self.assertIsNone(pad.error)

    def test_a_window_that_does_not_show_fails_to_open_and_a_failed_check_closes_it(self):
        with tempfile.TemporaryDirectory() as folder:
            gone = Path(folder) / "gone.py"
            gone.write_text("import sys; sys.exit(37)", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not open \\(exit code 37\\)"):
                pinpad.PinPad(lambda digits: {}, command=[sys.executable, "-I", str(gone)]).open()
            window, answers = Path(folder) / "window.py", Path(folder) / "answers.json"
            window.write_text(WINDOW, encoding="utf-8")

            def broken(digits: str) -> dict:
                raise PermissionError("the PIN state cannot be written")

            pad = pinpad.PinPad(broken, command=[sys.executable, "-I", str(window), str(answers)])
            pad.open()
            pad.wait(20)
            pad.close()
        self.assertEqual(pad.results, ["error"], "the window closes after a failed check")
        self.assertIsInstance(pad.error, PermissionError)
        self.assertEqual(pinpad.reply_text("es", {"result": "error"}), "No se pudo comprobar el PIN: mira el ordenador")

    def test_the_window_tells_each_answer_in_its_language(self):
        self.assertEqual(pinpad.reply_text("es", {"result": "accepted"}), "PIN correcto")
        self.assertEqual(
            pinpad.reply_text("es", {"result": "wrong", "tries_left": 1, "then": "lock"}),
            "PIN incorrecto: 1 intento más antes de que se bloquee",
        )
        self.assertEqual(
            pinpad.reply_text("en", {"result": "paused", "minutes_left": 12}), "Too many wrong tries: try again in 12 minutes"
        )
        self.assertEqual(pinpad.reply_text("es", {"result": "invalid"}), "Un PIN son de 4 a 8 cifras")
        self.assertIn("unlock", pinpad.reply_text("en", {"result": "locked"}))

    def test_a_typed_pin_counts_for_the_conversation_with_the_owner_even_out_of_view(self):
        with temp_home(CAMERA_ENV):
            config = Config.load()
            owner = enroll_owner("Jordi")
            set_quick_pin()
            elsewhere = FakeElsewhere()
            runner = ToolRunner(
                config,
                RecordingBody(config, time_scale=0),
                FakeOut(),
                vision=VisionState("on-demand"),
                elsewhere=elsewhere,
                keypad=True,
            )
            with_owner = Audience("home", "", (owner,))
            # At the computer, out of the camera's view: the conversation is still his.
            runner.meet(lambda: Audience("home", ""), "talk-1", with_owner)
            self.assertTrue(runner.run("pin_pad", {}).result["ok"])
            self.assertEqual(runner.verify_typed("1111"), {"result": "wrong", "tries_left": 2, "then": "pause"})
            self.assertEqual(runner.verify_typed("4721"), {"result": "accepted"})
            runner.meet(lambda: with_owner, "talk-1", with_owner)
            self.assertTrue(runner.run("look_at_place", {"place": "oficina"}).result["ok"])
            # Someone unknown in view, or another person's conversation: not checked, not counted.
            runner.meet(lambda: Audience("home", "", (owner,), guests=1), "talk-2", with_owner)
            self.assertEqual(runner.verify_typed("9999")["result"], "refused")
            runner.meet(lambda: Audience("home", ""), "talk-3", Audience("home", ""))
            self.assertEqual(runner.verify_typed("9999")["result"], "refused")
            self.assertIn("Only your owner", runner.run("pin_pad", {}).result["error"])
            self.assertEqual(pin.status()["failures"], 0)
            plain = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"))
            self.assertIn("Unknown tool", plain.run("pin_pad", {}).result["error"])
