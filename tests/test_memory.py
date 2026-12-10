import argparse
import copy
import io
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opticnerve import memory, store
from opticnerve.brains import ollama as brain
from opticnerve.cli import main
from opticnerve.errors import ConfigError
from opticnerve.memory import PET, PLACE, Audience, Learning
from opticnerve.people import EMBEDDING_SIZE, people_dir, save_person
from opticnerve.store import connect, pet_path, place_path
from opticnerve.talk import TalkMemory

from .helpers import here_now, temp_home

REPO_ROOT = Path(__file__).resolve().parents[1]
ENROLLED = datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc)
CONFIG = SimpleNamespace(place="home", camera_profile="", learn_from_talk=True)


def enroll(name, role="member", places=("home",), learn=None):
    template = [1.0] + [0.0] * (EMBEDDING_SIZE - 1)
    return save_person(name, role, list(places) if role == "member" else [], [template], ENROLLED, learn=learn)


def keep(scope, text, place="home", source=(None, "owner"), **fields):
    return memory.add_fact(scope, place, text, explicit=fields.pop("explicit", True), source=source, camera="", **fields)


class Brain:
    """A mind brain that answers one consolidation call with ``answer`` and remembers what it got."""

    def __init__(self, **answer):
        self.answer = {"summary": "They talked.", "topic": None, "parked": [], **answer}
        self.calls = []

    def think(self, instructions, prompt, images=()):
        self.calls.append((instructions, json.loads(prompt)))
        return json.dumps(self.answer)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(temp_home())

    def test_reading_a_memory_never_written_makes_no_file(self):
        audience = Audience("home", "")
        self.assertEqual(memory.memory_block(audience), "")
        self.assertEqual(memory.recall(audience, "green tea"), [])
        self.assertEqual(TalkMemory(here_now, "home").context(), "")
        self.assertFalse((self.home / "pet").exists() or (self.home / "places").exists())

    def test_a_fact_is_one_clean_line_kept_once_with_an_id_of_its_store(self):
        fact = keep(PET, "  Le llaman   Bolita. ")
        self.assertEqual((fact.id, fact.text), ("pet-1", "Le llaman Bolita."))
        self.assertEqual(keep(PLACE, "The boiler is in the garage.").id, "place-1", "each store numbers its own")
        with self.assertRaisesRegex(ConfigError, "Already remembered as pet-1"):
            keep(PET, "le llaman bolita")
        for bad, why in (
            ("x" * 201, "at most 200"),
            ("a\x07b", "control characters"),
            (" ... ", "needs some words"),
            (3, "text"),
        ):
            with self.assertRaisesRegex(ConfigError, why):
                keep(PET, bad)
        dry = keep(PET, "Likes the sun.", dry_run=True)
        self.assertEqual(dry.id, "pet-2")
        self.assertEqual(memory.active_facts(PET, "home")[1], 1, "a dry run keeps nothing")
        memory.forget_fact(PET, "home", 1)
        self.assertEqual(keep(PET, "Likes the sun.").id, "pet-2", "a forgotten id is never given again")

    def test_a_person_store_exists_only_while_they_are_enrolled(self):
        with self.assertRaisesRegex(ConfigError, "Nobody with the id 'ana' is enrolled"):
            keep("ana", "Likes tea.")
        enroll("Ana")
        self.assertEqual(keep("ana", "Likes tea.").id, "ana-1")
        self.assertTrue((people_dir() / "ana" / "memory.db").is_file())
        with self.assertRaisesRegex(ConfigError, "taken by the pet's own memory"):
            enroll("Pet")

    def test_forgetting_erases_the_fact_its_older_versions_and_the_lines_they_came_from(self):
        jordi = enroll("Jordi", "owner")
        talk = TalkMemory(here_now, "home")
        talk.add(
            "c1",
            [("2026-11-21T10:00+01:00", "user", "me encanta el té matcha"), ("2026-11-21T10:00+01:00", "assistant", "¡anotado!")],
            "jordi",
            True,
        )
        talk.add("c1", [("2026-11-21T10:01+01:00", "user", "y ahora prefiero el té rooibos")], "jordi", True)
        old = keep("jordi", "Le gusta el té matcha.", explicit=False, source=("jordi", "owner"), lines=[1, 2])
        new = keep("jordi", "Prefiere el té rooibos.", explicit=False, source=("jordi", "owner"), lines=[3], replaces=old.number)
        with self.assertRaisesRegex(ConfigError, "not a learned fact that can be updated"):
            keep("jordi", "Otro.", explicit=False, source=("jordi", "owner"), replaces=old.number)
        self.assertEqual([fact.id for fact in memory.active_facts("jordi", "home")[0]], [new.id], "the old version is archived")
        talk.consolidate(Brain(), "Spanish")  # the summary now covers those lines
        result = memory.forget(Audience("home", "", (jordi,)), new.id)
        self.assertEqual((result["other_versions"], result["lines_purged"]), (1, 3))
        self.assertEqual(memory.active_facts("jordi", "home")[1], 0)
        self.assertEqual(talk.snapshot()["turns"], [])
        self.assertEqual(talk.snapshot()["state"]["summary"], "", "a summary that may hold them goes too")
        store = people_dir() / "jordi" / "memory.db"
        for path in (store, store.with_name("memory.db-wal")):
            if path.exists():
                self.assertNotIn("rooibos".encode(), path.read_bytes(), path)
                self.assertNotIn("matcha".encode(), path.read_bytes(), path)
        with self.assertRaises(memory.Refused) as refused:
            keep("jordi", "Prefiere el té rooibos.", explicit=False, source=("jordi", "owner"))
        self.assertEqual(refused.exception.reason, "forgotten")
        self.assertEqual(keep("jordi", "Prefiere el té rooibos.").id, "jordi-3", "asking to keep it again lifts the tombstone")

    def test_the_pet_counts_its_conversations_and_games(self):
        memory.count("conversation")
        stats = memory.count("game")
        self.assertEqual((stats["conversations"], stats["games_played"]), (1, 1))
        self.assertTrue(stats["first_seen"].endswith("+00:00"))
        with self.assertRaisesRegex(ConfigError, "Unknown memory stats event"):
            memory.count("dance")

    def test_two_processes_writing_one_place_lose_nothing(self):
        # Two cameras of one place, each its own live process: lines and facts in the same store.
        child = (
            "import sys\n"
            "from datetime import datetime, timezone\n"
            "from opticnerve import memory, store\n"
            "from opticnerve.talk import TalkMemory\n"
            "name = sys.argv[1]\n"
            "talk = TalkMemory(lambda: datetime.now(timezone.utc), 'home', name)\n"
            "for index in range(8):\n"
            "    talk.add(f'{name}-{index}', [('2026-11-21T10:00+00:00', 'user', f'{name} line {index}')])\n"
            "    memory.add_fact('place', 'home', f'{name} fact {index}', explicit=True, source=(None, 'guest'), camera=name)\n"
            "    memory.count('conversation')\n"
        )
        processes = [
            subprocess.Popen([sys.executable, "-c", child, name], cwd=REPO_ROOT, env=dict(os.environ), stderr=subprocess.PIPE)
            for name in ("salon", "cocina")
        ]
        errors = [process.communicate(timeout=120)[1].decode("utf-8", "replace") for process in processes]
        self.assertEqual([process.returncode for process in processes], [0, 0], errors)
        facts, total = memory.active_facts(PLACE, "home")
        self.assertEqual((total, len({fact.number for fact in facts})), (16, 16))
        turns = TalkMemory(here_now, "home").snapshot(100)["turns"]
        self.assertEqual(len({turn["seq"] for turn in turns}), 16)
        self.assertEqual(memory.stats()["conversations"], 16)


class AudienceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home())
        self.jordi = enroll("Jordi", "owner")
        self.mother = enroll("Carmen", "member", ["home"])
        keep("jordi", "Le gusta el té verde.", source=("jordi", "owner"))
        keep("carmen", "Riega las plantas los lunes.", source=("carmen", "member"))
        keep(PLACE, "El fontanero viene el martes.", source=(None, "guest"))
        keep(PLACE, "La caldera está en el garaje.", place="oficina")
        keep(PET, "Jordi lo llama Bolita.", explicit=False, source=("jordi", "owner"))

    def block(self, *known, guests=0):
        return memory.memory_block(Audience("home", "", tuple(known), guests))

    def test_each_person_hears_only_their_own_facts_and_the_owner_too(self):
        alone = self.block(self.jordi)
        self.assertIn("What you know about Jordi (your owner):", alone)
        self.assertIn("- [jordi-1] Le gusta el té verde. (Jordi asked you to keep it, ", alone)
        self.assertIn("- [place-1] El fontanero viene el martes. (someone you did not recognize (unverified) asked", alone)
        self.assertIn("- [pet-1] Jordi lo llama Bolita. (you learned it talking with Jordi", alone)
        self.assertNotIn("plantas", alone)
        self.assertNotIn("caldera", alone, "another place stays there")
        together = self.block(self.jordi, self.mother)
        self.assertIn("plantas", together, "what she shares the owner may hear")
        self.assertNotIn("té verde", together, "what the owner shares is not for her")
        self.assertIn("plantas", self.block(self.mother))

    def test_a_guest_in_view_keeps_people_out_and_only_guests_keep_the_place_out(self):
        with_guest = self.block(self.jordi, guests=1)
        self.assertNotIn("té verde", with_guest)
        self.assertIn("fontanero", with_guest)
        only = self.block(guests=2)
        self.assertNotIn("fontanero", only)
        self.assertIn("Bolita", only, "what the pet knows about itself is for anyone")
        self.assertIn("fontanero", self.block(), "nobody told apart: the place, never a person")

    def test_the_block_is_bounded_and_says_what_it_left_out(self):
        for index in range(12):
            keep(PLACE, f"House fact number {index} " + "x" * 120)
        text = memory.memory_block(Audience("home", "", (self.jordi,)), budget=900)
        self.assertLessEqual(len(text), 900)
        self.assertIn("more facts not shown: recall searches them", text)
        self.assertIn("té verde", text, "every section gets its share")
        found = memory.recall(Audience("home", "", (self.jordi,)), "number 7")
        self.assertTrue(found and all("number" in fact.text for fact in found))

    def test_recall_finds_word_forms_only_behind_open_doors(self):
        guest = Audience("home", "", (), 1)
        self.assertEqual([fact.id for fact in memory.recall(guest, "fontaneros martes")], [])
        jordi = Audience("home", "", (self.jordi,))
        self.assertEqual([fact.id for fact in memory.recall(jordi, "fontaneros")], ["place-1"], "plural finds singular")
        self.assertEqual([fact.id for fact in memory.recall(jordi, "verde plantas")], ["jordi-1"])
        with self.assertRaisesRegex(ConfigError, "needs words"):
            memory.recall(jordi, "té")

    def test_who_may_keep_and_forget_what(self):
        guest, mother = Audience("home", "", (), 1), Audience("home", "", (self.mother,))
        nobody = Audience("home", "", ())
        with self.assertRaisesRegex(ConfigError, "do not recognize the one person"):
            memory.remember(nobody, "Le gusta el café.", "person")
        with self.assertRaisesRegex(ConfigError, "Only someone you recognize"):
            memory.remember(guest, "Se llama Pelusa.", "pet")
        told = memory.remember(guest, "La llave está bajo la maceta.", "place", conversation="c9")
        self.assertEqual((told.source_id, told.source_role, told.conversation), (None, "guest", "c9"))
        with self.assertRaisesRegex(ConfigError, "not a fact you may talk about here"):
            memory.forget(guest, told.id)
        with self.assertRaisesRegex(ConfigError, "not a fact you may talk about here"):
            memory.forget(mother, "jordi-1")
        mine = memory.remember(mother, "Le gustan las rosas.", "person")
        self.assertEqual((mine.id, mine.source_id), ("carmen-2", "carmen"))
        self.assertEqual(memory.forget(mother, mine.id, dry_run=True)["dry_run"], True)
        memory.forget(mother, "[carmen-2]")
        with self.assertRaisesRegex(ConfigError, "Only the person a fact is about"):
            memory.forget(mother, told.id)
        with self.assertRaisesRegex(ConfigError, "Only the person a fact is about"):
            memory.forget(Audience("home", "", (self.jordi,), 1), told.id)  # the guest beside the owner may be asking
        memory.forget(Audience("home", "", (self.jordi,)), told.id)
        owner_cli = Audience.owner(CONFIG)
        self.assertEqual(owner_cli.speaker, self.jordi)
        memory.forget(owner_cli, "carmen-1")
        with self.assertRaisesRegex(ConfigError, "fact ids look like"):
            memory.forget(owner_cli, "f3")


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home())
        self.jordi = enroll("Jordi", "owner")
        self.mother = enroll("Carmen", "member", ["home"])
        self.talk = TalkMemory(here_now, "home")
        self.talk.add(
            "c1",
            [
                ("2026-11-21T10:00+01:00", "user", "me encanta el té verde"),
                ("2026-11-21T10:00+01:00", "assistant", "¡qué rico!"),
                ("2026-11-21T10:01+01:00", "user", "y te voy a llamar Bolita"),
            ],
            "jordi",
            True,
        )
        self.talk.add("c2", [("2026-11-21T11:00+01:00", "user", "riego los lunes")], "carmen", False)
        self.talk.add("c3", [("2026-11-21T12:00+01:00", "user", "soy un visitante")])

    def test_one_call_folds_the_talk_and_learns_with_provenance_each_operation_on_its_own(self):
        keep("jordi", "Vive en Miami.", source=("jordi", "owner"))
        brain = Brain(
            facts=[
                {"about": "jordi", "text": "Le encanta el té verde.", "from": [1, 2], "replaces": None},
                {"about": "pet", "text": "Jordi lo llama Bolita.", "from": [3]},
                {"about": "carmen", "text": "Riega los lunes.", "from": [4]},
                {"about": "place", "text": "Hay un visitante.", "from": [5]},
                {"about": "jordi", "text": "Otra cosa.", "from": [99]},
                {"about": "jordi", "text": "Vive en Florida.", "from": [1], "replaces": "jordi-1"},
                {"about": "nadie", "text": "x", "from": [1]},
            ]
        )
        state = self.talk.consolidate(brain, "Spanish", Learning("home"))
        self.assertEqual(len(brain.calls), 1, "one call per conversation, summary and learning together")
        instructions, sent = brain.calls[0]
        self.assertIn("The pet also learns", instructions)
        self.assertIn("in Spanish (at most 200", instructions)
        self.assertEqual(sorted(sent["memory"]["subjects"]), ["jordi", "pet", "place"], "carmen did not allow learning")
        self.assertEqual(sent["memory"]["subjects"]["jordi"]["known"][0]["kept_on_purpose"], True)
        self.assertEqual([line["who"] for line in sent["new_lines"]], ["jordi", "pet", "jordi", "carmen", "person"])
        self.assertEqual(state["summary"], "They talked.")
        self.assertEqual(state["learned"]["learned"], ["jordi-2", "pet-1"])
        self.assertEqual(
            [item["reason"] for item in state["learned"]["refused"]], ["about", "lines", "lines", "replaces", "about"]
        )
        tea = memory.get_fact("jordi", "home", 2)
        self.assertEqual(
            (tea.explicit, tea.source_id, tea.source_role, tea.conversation, tea.lines), (False, "jordi", "owner", "c1", (1, 2))
        )
        self.assertEqual(memory.get_fact(PET, "home", 1).source_id, "jordi")
        self.assertIsNone(self.talk.consolidate(brain, "Spanish", Learning("home")), "nothing pending")

    def test_evidence_is_what_the_person_said_in_one_conversation(self):
        self.talk.add("c4", [("2026-11-21T13:00+01:00", "user", "y me gusta el mar")], "jordi", True)
        brain = Brain(
            facts=[
                {"about": [], "text": "x", "from": [1]},
                {"about": "jordi", "text": "Al pet le parece rico.", "from": [2]},
                {"about": "jordi", "text": "Le gusta el té y el mar.", "from": [1, 6]},
                {"about": "jordi", "text": "Le encanta el té verde.", "from": [1, 2]},
            ]
        )
        state = self.talk.consolidate(brain, "Spanish", Learning("home"))
        self.assertEqual(state["learned"]["learned"], ["jordi-1"], "a bad operation does not stop the next ones")
        self.assertEqual([item["reason"] for item in state["learned"]["refused"]], ["about", "lines", "lines"])

    def test_the_camera_switch_holds_for_lines_said_before_it_was_turned_off(self):
        brain = Brain(facts=[{"about": "jordi", "text": "Le encanta el té verde.", "from": [1]}])
        self.talk.consolidate(brain, "Spanish", Learning("home", allowed=False))
        self.assertNotIn("subjects", brain.calls[0][1].get("memory", {}))
        self.assertEqual(memory.active_facts("jordi", "home")[1], 0)

    def test_what_a_person_allows_now_wins_and_nobody_learning_means_no_learning_part(self):
        from opticnerve.people import set_learn

        set_learn("Jordi", "explicit")
        brain = Brain(facts=[{"about": "jordi", "text": "Le encanta el té verde.", "from": [1]}])
        state = self.talk.consolidate(brain, "Spanish", Learning("home"))
        self.assertNotIn("memory", brain.calls[0][1])
        self.assertNotIn("learned", state)
        self.assertEqual(memory.active_facts("jordi", "home")[1], 0)

    def test_a_fact_kept_during_a_conversation_gets_the_lines_where_it_was_said(self):
        kept = memory.remember(Audience("home", "", (self.mother,)), "Riega las plantas los lunes.", "person", conversation="c2")
        brain = Brain(sources={kept.id: [4], "jordi-9": [1]}, facts=[])
        state = self.talk.consolidate(brain, "Spanish", Learning("home"))
        self.assertEqual(brain.calls[0][1]["memory"]["kept_now"], [{"id": "carmen-1", "text": "Riega las plantas los lunes."}])
        self.assertEqual(state["learned"]["sourced"], ["carmen-1"])
        self.assertEqual(memory.get_fact("carmen", "home", 1).lines, (4,))
        self.assertEqual(memory.forget(Audience.owner(CONFIG), kept.id)["lines_purged"], 1)
        self.assertNotIn("riego", json.dumps(self.talk.snapshot()["turns"]))

    def test_another_camera_folding_first_wins_and_deleting_a_person_erases_their_lines(self):
        class Racing(Brain):
            def think(inner, instructions, prompt, images=()):
                TalkMemory(here_now, "home").consolidate(Brain(), "Spanish")
                return super().think(instructions, prompt, images)

        self.assertIsNone(self.talk.consolidate(Racing(), "Spanish", Learning("home")))
        self.assertEqual(self.talk.snapshot()["state"]["consolidated_through"], 5)
        memory.remember(Audience("home", "", (self.mother,)), "Le gusta el sol.", "place")
        from opticnerve.commands.people import cmd_people_delete

        with redirect_stdout(io.StringIO()):
            cmd_people_delete(argparse.Namespace(name="Carmen", yes=True))
        turns = self.talk.snapshot()["turns"]
        self.assertEqual({turn["speaker"] for turn in turns}, {None, "jordi"})
        # Carmen's line was hers and the owner's: untied it would reach everyone of the place, so it goes.
        self.assertNotIn("riego los lunes", [turn["text"] for turn in turns])
        self.assertIn("soy un visitante", [turn["text"] for turn in turns])
        self.assertEqual(self.talk.snapshot()["state"]["summary"], "", "the summary that held her line went too")
        self.assertIsNone(memory.get_fact(PLACE, "home", 1).source_id)
        self.assertIn("someone no longer enrolled", memory.memory_block(Audience("home", "")))


class WhatStaysWithWhomTests(unittest.TestCase):
    """Rule 5 doors beyond the facts: the lines said, the summary, unclear faces, places, who asks."""

    def setUp(self):
        self.enterContext(temp_home())
        self.jordi = enroll("Jordi", "owner")
        self.carmen = enroll("Carmen", "member", ["home", "shield"])
        self.luis = enroll("Luis", "member", ["home"])
        self.talk = TalkMemory(here_now, "home")
        self.talk.add("c1", [("2026-11-21T10:00+01:00", "user", "mi médico es el doctor Ruiz")], "carmen", False)
        self.talk.add("c2", [("2026-11-21T11:00+01:00", "user", "¿hay alguien?")])

    def test_what_a_person_said_reaches_only_them_and_the_owner(self):
        def text(*known, guests=0):
            return self.talk.context(hear=Audience("home", "", tuple(known), guests).may_hear)

        self.assertIn("doctor Ruiz", text(self.carmen))
        self.assertIn("doctor Ruiz", text(self.jordi), "the owner may hear it")
        self.assertNotIn("doctor Ruiz", text(self.luis), "another member of the place may not")
        self.assertNotIn("doctor Ruiz", text(), "nor a voice the pet cannot tell")
        self.assertIn("¿hay alguien?", text(self.luis), "a line nobody was recognized in is the place's")
        self.assertEqual(text(guests=1), "", "only guests: nothing of the place")
        self.talk.consolidate(Brain(summary="Carmen habló de su médico."), "Spanish")
        self.assertIn("Carmen habló de su médico", text(self.jordi))
        self.assertNotIn("médico", text(self.luis), "a summary that holds her is hers too")
        self.assertEqual(self.talk.history(hear=Audience("home", "", (self.luis,)).may_hear), [])

    def test_an_unclear_face_in_view_keeps_personal_things_out(self):
        keep("jordi", "Le gusta el té verde.", source=("jordi", "owner"))
        unsure = Audience("home", "", (self.jordi,), 0, 1)
        self.assertIsNone(unsure.speaker)
        self.assertEqual(unsure.readers, ())
        self.assertNotIn("té verde", memory.memory_block(unsure))
        self.assertIn("té verde", memory.memory_block(Audience("home", "", (self.jordi,))))

    def test_a_member_s_facts_and_the_pet_s_stay_in_the_place_they_were_said(self):
        keep("carmen", "Su médico es el doctor Ruiz.", place="shield", source=("carmen", "member"))
        keep("jordi", "Vive en Miami.", place="shield", source=("jordi", "owner"))
        keep(PET, "Carmen lo llama Pelusa.", place="shield", explicit=False, source=("carmen", "member"))
        keep(PET, "Jordi lo llama Bolita.", place="shield", explicit=False, source=("jordi", "owner"))
        at_home = memory.memory_block(Audience("home", "", (self.carmen,)))
        self.assertNotIn("Ruiz", at_home)
        self.assertNotIn("Pelusa", at_home, "what the pet learned from her stays in Mollet")
        self.assertIn("Bolita", at_home, "what the owner taught it goes everywhere")
        self.assertIn("Ruiz", memory.memory_block(Audience("shield", "", (self.carmen,))))
        self.assertIn("Miami", memory.memory_block(Audience("home", "", (self.jordi,))), "the owner's facts travel")
        self.assertEqual(memory.recall(Audience("home", "", (self.carmen,)), "médico"), [])
        with self.assertRaisesRegex(ConfigError, "not a fact you may talk about here"):
            memory.forget(Audience("home", "", (self.carmen,)), "carmen-1")
        self.assertIn("Ruiz", json.dumps([fact.as_dict() for fact in memory.active_facts("carmen", "home", everywhere=True)[0]]))

    def test_the_same_words_in_another_place_are_that_place_s_own_fact(self):
        first = keep(PET, "Carmen lo llama Pelusa.", place="shield", source=("carmen", "member"))
        again = keep(PET, "Carmen lo llama Pelusa.", place="home", source=("carmen", "member"))
        self.assertNotEqual(first.id, again.id, "a fact said in Mollet neither blocks nor reveals itself at home")
        with self.assertRaisesRegex(memory.Refused, "Already remembered as " + again.id):
            keep(PET, "Carmen lo llama Pelusa.", place="home", source=("carmen", "member"))
        owners = keep(PET, "Carmen lo llama Pelusa.", place="home", source=("jordi", "owner"))
        self.assertNotIn(owners.id, (first.id, again.id), "what the owner teaches goes everywhere: its own fact")
        # What the owner's pet learned at home is not a member's to make theirs elsewhere.
        learned = keep(PET, "Le gusta el jazz.", place="home", source=("jordi", "owner"), explicit=False)
        with self.assertRaisesRegex(memory.Refused, "Already remembered as " + learned.id):
            keep(PET, "Le gusta el jazz.", place="shield", source=("carmen", "member"))
        self.assertFalse([fact for fact in memory.active_facts(PET, "home")[0] if fact.id == learned.id][0].explicit)
        kept = keep(PET, "Le gusta el jazz.", place="shield", source=("jordi", "owner"))
        self.assertEqual((kept.id, kept.explicit), (learned.id, True), "the owner keeps on purpose what they taught, anywhere")

    def test_who_told_the_pet_is_named_only_to_whom_may_hear_them(self):
        keep(PET, "Le gusta el sol.", source=("jordi", "owner"))
        self.assertIn("(Jordi asked you to keep it", memory.memory_block(Audience("home", "", (self.jordi,))))
        self.assertIn("(someone you know asked you to keep it", memory.memory_block(Audience("home", "", (), 1)))

    def test_forgetting_with_a_reader_open_says_the_wal_still_holds_it(self):
        import sqlite3

        fact = keep("jordi", "Le gusta el té verde.", source=("jordi", "owner"))
        reader = sqlite3.connect(people_dir() / "jordi" / "memory.db")
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM facts").fetchone()
            with patch.object(store, "BUSY_SECONDS", 0.05):
                self.assertFalse(memory.forget_fact("jordi", "home", fact.number)["wiped"])
        finally:
            reader.close()
        self.assertTrue(memory.forget_fact("jordi", "home", keep("jordi", "Otra.", source=("jordi", "owner")).number)["wiped"])

    def test_a_rehearsal_creates_no_store(self):
        self.assertEqual(
            memory.remember(Audience("home", "", (self.jordi,)), "Le gusta el sol.", "pet", dry_run=True).id, "pet-1"
        )
        self.assertFalse(pet_path().exists())

    def test_lines_erased_while_the_brain_thinks_never_come_back_in_the_summary(self):
        class Slow(Brain):
            def think(inner, instructions, prompt, images=()):
                self.talk.purge([1])
                return super().think(instructions, prompt, images)

        self.assertIsNone(self.talk.consolidate(Slow(summary="Su médico es el doctor Ruiz."), "Spanish"))
        state = self.talk.snapshot()["state"]
        self.assertEqual((state["summary"], state["consolidated_through"]), ("", 0))

    def test_deleting_a_person_drops_a_summary_that_holds_them(self):
        self.talk.consolidate(Brain(summary="Carmen habló de su médico."), "Spanish")
        memory.drop_person("carmen")
        state = self.talk.snapshot()["state"]
        self.assertEqual((state["summary"], state["speakers"]), ("", []))
        self.assertEqual({turn["speaker"] for turn in self.talk.snapshot()["turns"]}, {None})


class SleepBrain:
    """Merges the learned facts that start alike and archives the ones marked passing; remembers what it got."""

    def __init__(self):
        self.calls = []

    def think(self, instructions, prompt, images=()):
        data = json.loads(prompt)
        self.calls.append((instructions, data))
        groups = {}
        for fact in data["learned"]:
            groups.setdefault(fact["text"].split(" #")[0], []).append(fact["id"])
        merges = [
            {"ids": ids, "text": f"{start} (merged {len(ids)})"}
            for start, ids in groups.items()
            if len(ids) > 1 and not start.startswith("Passing")
        ]
        archive = [fact["id"] for fact in data["learned"] if fact["text"].startswith("Passing")]
        return json.dumps({"merge": merges[: memory.SLEEP_MERGES], "archive": archive})


def kept_facts(scope):
    """What someone asked to keep in a store, all of it: id, text, flag, source, place, time."""
    with connect(memory.store_path(scope, "home")) as db:
        return [
            tuple(row)
            for row in db.execute(
                "SELECT id, text, explicit, source_id, source_role, place, said_at, status FROM facts WHERE explicit = 1 ORDER BY id"
            )
        ]


class SleepTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home())
        self.jordi = enroll("Jordi", "owner")

    def learn(self, scope, text, day, source=("jordi", "owner")):
        fact = keep(scope, text, explicit=False, source=source)
        with connect(memory.store_path(scope, "home")) as db:
            db.execute("UPDATE facts SET said_at = ? WHERE id = ?", (f"2026-11-{day:02d}T10:00:00+00:00", fact.number))
        return fact

    def test_a_week_of_nights_keeps_every_explicit_fact_and_a_bounded_live_block(self):
        from opticnerve.live import MemorySleeper

        brain = SleepBrain()
        clock = {"now": None}
        config = SimpleNamespace(place="home", quiet_hours=(23 * 60, 8 * 60), now=lambda: clock["now"])
        # Two cameras of one place: only one sleeps each night.
        sleepers = [MemorySleeper(config, brain, "Spanish", [].append) for _ in range(2)]
        with patch.object(memory, "ACTIVE_LEARNED", 6):
            for day in range(1, 8):
                keep("jordi", f"Kept on purpose on day {day}.", source=("jordi", "owner"))
                learned_ids = [
                    keep("jordi", f"Day {day} likes thing {index % 3} #{index}", explicit=False, source=("jordi", "owner")).number
                    for index in range(3)
                ]
                learned_ids.append(keep("jordi", f"Passing note {day}-0", explicit=False, source=("jordi", "owner")).number)
                with connect(memory.store_path("jordi", "home")) as db, store.write(db):
                    stamp = f"2026-11-{day:02d}T10:00:00+00:00"
                    db.executemany("UPDATE facts SET said_at = ? WHERE id = ?", [(stamp, fid) for fid in learned_ids])
                before = kept_facts("jordi")
                clock["now"] = datetime(2026, 11, day + 1, 2, 0, tzinfo=timezone.utc)
                for sleeper in sleepers:
                    sleeper.check()
                self.assertEqual(kept_facts("jordi"), before, "what someone asked to keep is untouched, text and all")
            self.assertEqual(sum(sleeper.nights for sleeper in sleepers), 7, "one sleep a night for the place")
            self.assertEqual(len(brain.calls), 7, "one call a night for the person, never per turn")
            active, total = memory.active_facts("jordi", "home")
            self.assertLessEqual(total - 7, memory.ACTIVE_LEARNED, "the learned facts kept active are bounded")
        self.assertGreater(memory.archived_count("jordi", "home"), 0)
        block = memory.memory_block(Audience("home", "", (self.jordi,)))
        self.assertLessEqual(len(block), memory.BLOCK_CHARS)
        self.assertIn("Kept on purpose on day 7.", block)
        self.assertTrue(all(call[1]["kept_on_purpose"] for call in brain.calls))
        self.assertIn("Jordi, a person the pet knows", brain.calls[0][0])
        self.assertEqual(memory.sleep("home", brain, "Spanish")["jordi"]["asked"], 0, "nothing new: no call")

    def test_a_merged_fact_keeps_its_versions_and_forgetting_any_of_them_takes_it(self):
        talk = TalkMemory(here_now, "home")
        talk.add(
            "c1",
            [("2026-11-21T10:00+01:00", "user", "me gusta el té"), ("2026-11-21T10:01+01:00", "user", "el té verde")],
            "jordi",
            True,
        )
        one = keep("jordi", "Le gusta el té.", explicit=False, source=("jordi", "owner"), lines=[1], conversation="c1")
        two = keep("jordi", "Le gusta el té verde.", explicit=False, source=("jordi", "owner"), lines=[2], conversation="c1")

        class Merge:
            def think(self, instructions, prompt, images=()):
                return json.dumps(
                    {"merge": [{"ids": [one.id, two.id], "text": "Le encanta el té, sobre todo el verde."}], "archive": []}
                )

        self.assertEqual(memory.sleep("home", Merge(), "Spanish")["jordi"]["merged"], ["jordi-3"])
        merged = memory.get_fact("jordi", "home", 3)
        self.assertEqual((merged.lines, merged.conversation, merged.said_at), ((1, 2), "c1", two.said_at))
        result = memory.forget(Audience("home", "", (self.jordi,)), one.id)
        self.assertEqual((result["forgot"]["id"], result["other_versions"], result["lines_purged"]), ("jordi-1", 2, 2))
        self.assertEqual(memory.recall(Audience("home", "", (self.jordi,)), "verde"), [], "the merge that held it went too")

    def test_every_sleep_operation_is_checked_on_its_own(self):
        a = self.learn("jordi", "Likes tea.", 1)
        b = self.learn("jordi", "Likes green tea.", 1)
        kept = keep("jordi", "Lives in Miami.", source=("jordi", "owner"))

        class Mixed:
            def think(self, instructions, prompt, images=()):
                return json.dumps(
                    {
                        "merge": [
                            {"ids": [a.id], "text": "x"},
                            {"ids": [a.id, kept.id], "text": "x"},
                            {"ids": [a.id, b.id], "text": 7},
                        ],
                        "archive": [kept.id, "jordi-99", b.id],
                    }
                )

        result = memory.sleep("home", Mixed(), "Spanish")["jordi"]
        self.assertEqual([item.get("reason") for item in result["refused"] if "merge" in item], ["ids", "ids", "text"])
        self.assertEqual(result["archived"], 1)
        self.assertEqual(memory.get_fact("jordi", "home", kept.number).status, "active", "what someone asked to keep stays")

    def test_only_what_one_person_who_lets_it_learn_said_goes_to_one_call(self):
        carmen = enroll("Carmen", "member", ["home"], learn="conversation")
        self.learn(PET, "Jordi lo llama Bolita.", 1)
        self.learn(PET, "Jordi dice que es listo.", 1)
        self.learn(PET, "Carmen lo llama Pelusa.", 1, source=("carmen", "member"))
        self.learn(PET, "Se lo dijo alguien que ya no está.", 1, source=(None, "owner"))
        brain = SleepBrain()
        memory.sleep("home", brain, "Spanish")
        pet_calls = [data for instructions, data in brain.calls if "the pet itself" in instructions]
        self.assertEqual(
            [sorted(fact["text"] for fact in call["learned"]) for call in pet_calls],
            [
                ["Carmen lo llama Pelusa."],
                ["Jordi dice que es listo.", "Jordi lo llama Bolita."],
            ],
        )
        from opticnerve.people import set_learn

        set_learn(carmen.name, "explicit")
        self.learn(PET, "Carmen dice que es suave.", 2, source=("carmen", "member"))
        brain = SleepBrain()
        memory.sleep("home", brain, "Spanish")
        self.assertEqual(brain.calls, [], "what she said goes to no brain once she keeps only what she asks")
        with connect(memory.store_path(PET, "home")) as db:
            merged = db.execute("SELECT 1 FROM facts WHERE source_id IS NULL AND status = 'superseded'").fetchone()
        self.assertIsNone(merged, "a source nobody can tell is never merged")

    def test_a_fact_said_again_is_the_same_fact_even_from_the_archive(self):
        with patch.object(memory, "ACTIVE_LEARNED", 6):
            fact = self.learn("jordi", "Le gustan los gatos.", 1)
            for index in range(memory.ACTIVE_LEARNED):
                self.learn("jordi", f"Otra cosa número {index}.", 2)
            self.assertEqual(memory.sleep("home", None, "Spanish")["jordi"]["capped"], 1, "no brain: only the cap")
            self.assertEqual(memory.get_fact("jordi", "home", fact.number).status, "archived")
            self.assertNotIn("gatos", memory.memory_block(Audience("home", "", (self.jordi,)), budget=100000))
            again = keep("jordi", "le gustan los gatos", explicit=False, source=("jordi", "owner"))
            self.assertEqual((again.id, again.status), (fact.id, "active"), "learned again: the archived one lives again")
            kept = memory.remember(Audience("home", "", (self.jordi,)), "Le gustan los gatos.", "person")
            self.assertEqual((kept.id, kept.explicit), (fact.id, True), "asked to keep: kept on purpose from now on")

    def test_the_archive_is_still_found_and_what_is_found_lives_again(self):
        with patch.object(memory, "ACTIVE_LEARNED", 6):
            fact = self.learn("jordi", "Le gustan los gatos.", 1)
            for index in range(memory.ACTIVE_LEARNED):
                self.learn("jordi", f"Otra cosa número {index}.", 2)
            memory.sleep("home", None, "Spanish")
            found = memory.recall(Audience("home", "", (self.jordi,)), "gato")
            self.assertEqual([(item.id, item.status) for item in found], [(fact.id, "active")])
            self.assertEqual(memory.get_fact("jordi", "home", fact.number).status, "active")
            self.assertEqual(memory.sleep("home", None, "Spanish")["jordi"]["capped"], 1, "used again: another one goes")
            self.assertEqual(memory.get_fact("jordi", "home", fact.number).status, "active")

    def test_a_failed_night_or_one_without_a_brain_leaves_the_new_facts_for_the_next(self):
        self.learn("jordi", "Le gusta el té.", 1)

        class Broken:
            def think(self, instructions, prompt, images=()):
                return json.dumps({"summary": "not what was asked"})

        result = memory.sleep("home", Broken(), "Spanish")["jordi"]
        self.assertEqual((result["asked"], result["errors"]), (1, ["ValueError"]))
        self.assertEqual(memory.sleep("home", None, "Spanish")["jordi"]["asked"], 0)
        brain = SleepBrain()
        self.assertEqual(memory.sleep("home", brain, "Spanish")["jordi"]["asked"], 1, "still new for a brain")

        class AddsWhileThinking(SleepBrain):
            def think(inner, instructions, prompt, images=()):
                self.learn("jordi", "Llegó mientras dormía.", 3)
                return super().think(instructions, prompt, images)

        self.learn("jordi", "Le gusta el café #1", 2)
        self.learn("jordi", "Le gusta el café #2", 2)
        self.assertEqual(memory.sleep("home", AddsWhileThinking(), "Spanish")["jordi"]["merged"], ["jordi-5"])
        brain = SleepBrain()
        memory.sleep("home", brain, "Spanish")
        self.assertIn("Llegó mientras dormía.", [fact["text"] for fact in brain.calls[0][1]["learned"]])
        self.assertEqual(memory.sleep("home", SleepBrain(), "Spanish")["jordi"]["asked"], 0)

    def test_a_correction_still_lands_on_a_fact_archived_meanwhile(self):
        tea = self.learn("jordi", "Le gusta el té.", 1)
        with connect(memory.store_path("jordi", "home")) as db:
            db.execute("UPDATE facts SET status = 'archived' WHERE id = ?", (tea.number,))
        coffee = keep("jordi", "Ahora prefiere el café.", explicit=False, source=("jordi", "owner"), replaces=tea.number)
        self.assertEqual(memory.get_fact("jordi", "home", tea.number).status, "superseded")
        self.assertEqual(coffee.id, "jordi-2")

    def test_a_place_sleeps_once_a_night_in_its_sleeping_hours(self):
        from datetime import timedelta as delta

        night = datetime(2026, 11, 22, 1, 30, tzinfo=timezone(delta(hours=1)))
        self.assertEqual(memory.night_of(night, (23 * 60, 8 * 60)), (True, "2026-11-21", 0.0))
        self.assertEqual(memory.night_of(night.replace(hour=12), (23 * 60, 8 * 60))[::2], (False, 10.5 * 3600))
        self.assertEqual(
            memory.night_of(night.replace(hour=3), None)[:2], (True, "2026-11-22"), "02:00-05:00 without quiet hours"
        )
        self.assertTrue(memory.claim_night("home", "2026-11-21"))
        self.assertFalse(memory.claim_night("home", "2026-11-21"), "another camera of the place does not sleep again")
        self.assertTrue(memory.claim_night("home", "2026-11-21", "capped_on"), "a camera without a brain only caps")
        self.assertTrue(memory.claim_night("home", "2026-11-22"))
        memory.release_night("home", "2026-11-22")
        self.assertTrue(memory.claim_night("home", "2026-11-22"), "a night whose sleep failed is tried again")

    def test_live_looks_at_once_and_when_the_window_begins_and_logs_no_text(self):
        from opticnerve.live import MemorySleeper

        self.learn("jordi", "Le gusta el té.", 1)
        self.learn("jordi", "Le gusta el té verde.", 1)
        clock = {"now": datetime(2026, 11, 22, 22, 50, tzinfo=timezone.utc)}
        config = SimpleNamespace(place="home", quiet_hours=(23 * 60, 8 * 60), now=lambda: clock["now"])
        records = []
        sleeper = MemorySleeper(config, SleepBrain(), "Spanish", records.append)
        self.assertEqual(sleeper.check(), 600.0, "ten minutes before the window: it looks again then")
        clock["now"] = datetime(2026, 11, 23, 2, 0, tzinfo=timezone.utc)
        sleeper.check()
        sleeper.check()
        self.assertEqual((sleeper.nights, [record["type"] for record in records]), (1, ["memory_sleep"]))
        self.assertNotIn("té", json.dumps(records, ensure_ascii=False))

        class Busy:
            def think(self, instructions, prompt, images=()):
                raise RuntimeError("HTTP 500: echo of the prompt: Le gusta el té")

        clock["now"] = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)
        self.learn("jordi", "Le gusta el sol.", 2)
        MemorySleeper(config, Busy(), "Spanish", records.append).check()
        self.assertEqual(records[-1]["stores"]["jordi"]["errors"], ["RuntimeError"])
        self.assertNotIn(
            "té", json.dumps(records[-1], ensure_ascii=False), "a provider's error never brings the prompt to the log"
        )

    def test_a_night_whose_release_failed_is_released_at_the_next_look(self):
        from opticnerve.live import MemorySleeper

        config = SimpleNamespace(
            place="home", quiet_hours=(23 * 60, 8 * 60), now=lambda: datetime(2026, 11, 23, 2, 0, tzinfo=timezone.utc)
        )
        sleeper = MemorySleeper(config, SleepBrain(), "Spanish", [].append)
        locked = sqlite3.OperationalError("database is locked")
        with patch("opticnerve.memory.sleep", side_effect=locked), patch("opticnerve.memory.release_night", side_effect=locked):
            with self.assertRaises(sqlite3.OperationalError):
                sleeper.check()
        self.assertFalse(memory.claim_night("home", "2026-11-22"), "still claimed: the release could not write")
        sleeper.check()
        self.assertEqual(sleeper.nights, 1, "released first, then slept on the same night")


class MemoryCommandTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(temp_home())

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_the_owner_adds_shows_searches_forgets_and_clears(self):
        enroll("Jordi", "owner")
        code, out, _ = self.run_cli("memory", "add", "--about", "Jordi", "likes", "green tea")
        self.assertEqual((code, json.loads(out)["remembered"]["id"]), (0, "jordi-1"))
        self.run_cli("memory", "add", "--about", "place", "the", "boiler", "is", "in", "the", "garage")
        code, _, err = self.run_cli("memory", "add", "--about", "Ana", "x")
        self.assertEqual(code, 2)
        self.assertIn("Nobody called 'Ana'", err)
        code, out, _ = self.run_cli("memory", "show")
        self.assertIn("About Jordi (the owner): 1 facts", out)
        self.assertIn("[place-1]", out)
        code, out, _ = self.run_cli("memory", "show", "--json")
        self.assertEqual([store["scope"] for store in json.loads(out)["stores"]], ["pet", "place", "jordi"])
        code, out, _ = self.run_cli("memory", "search", "boilers")
        self.assertEqual([fact["id"] for fact in json.loads(out)["facts"]], ["place-1"])
        code, out, _ = self.run_cli("memory", "forget", "jordi-1")
        self.assertEqual((code, json.loads(out)["forgot"]["text"]), (0, "likes green tea"))
        code, out, _ = self.run_cli("memory", "sleep")
        self.assertEqual((code, json.loads(out)["stores"]["place"]["asked"]), (0, False), "no --mind: only the cap")
        code, _, err = self.run_cli("memory", "clear")
        self.assertEqual(code, 2)
        self.assertIn("memory clear --yes", err)
        code, out, _ = self.run_cli("memory", "clear", "--yes")
        self.assertEqual(code, 0)
        self.assertIn(str(place_path("home")), json.loads(out)["cleared"])
        self.assertEqual(memory.active_facts(PLACE, "home")[1], 0)
        self.assertFalse(pet_path().exists(), "clearing creates nothing")


class ConverseMemoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home())
        self.config = SimpleNamespace(
            ollama_url="http://ollama.test:11434",
            ollama_model="memory-model",
            ollama_keep_alive="30m",
            video_source="camera",
            require_camera=Mock(),
            voice_aliases=lambda: {"default": {"id": "voice-id"}},
            persona="kawaii",
            language="en",
            pet_name="",
            speech="babble",
            place="home",
            camera_profile="",
            product_instructions="",
        )
        self.enterContext(patch.object(brain, "load_gestures", return_value={}))
        self.enterContext(patch.object(brain, "load_phrases", return_value={"didnt-understand": "Huh?"}))

    def opts(self, **overrides):
        values = {
            "stream": None,
            "speaker_stream": None,
            "voice": None,
            "dry_run": False,
            "no_speak": True,
            "ollama_url": None,
            "model": None,
            "video_source": None,
            "vision": "off",
            "snapshot": False,
            "snapshot_file": None,
            "thinking": "off",
            "text": "typed",
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def scripted_chat(self, tool_calls, seen):
        def fake_chat(_config, messages, tools, *_args, **_kwargs):
            seen.append((copy.deepcopy(messages), copy.deepcopy(tools)))
            if len(seen) == 1 and tool_calls:
                return {"role": "assistant", "content": "", "tool_calls": tool_calls}
            return {"role": "assistant", "content": "Got it!"}

        return fake_chat

    def test_typed_words_are_the_owners_and_heard_ones_anyone_s(self):
        enroll("Jordi", "owner")
        keep("jordi", "Likes green tea.", source=("jordi", "owner"))
        calls = [
            {"id": "r1", "function": {"name": "remember", "arguments": {"text": "Has two cats.", "about": "person"}}},
            {"id": "f1", "function": {"name": "forget", "arguments": json.dumps({"fact_id": "jordi-1"})}},
        ]
        seen = []
        with patch.object(brain, "ollama_chat", side_effect=self.scripted_chat(calls, seen)):
            result = brain.converse(self.config, "Remember my cats and forget the tea", self.opts())
        self.assertIn("- [jordi-1] Likes green tea.", seen[0][0][0]["content"])
        self.assertEqual(
            [action["result"] for action in result["actions"]],
            ["remembered [jordi-2] Has two cats.", "forgot [jordi-1] Likes green tea."],
        )
        tools = {tool["function"]["name"]: tool["function"] for tool in seen[0][1]}
        self.assertEqual(tools["remember"]["parameters"]["required"], ["text", "about"])
        self.assertEqual(tools["recall"]["parameters"]["required"], ["query"], "the block says recall finds the rest")
        self.assertIn("never what you see in images", tools["remember"]["description"])
        self.assertEqual(memory.stats()["conversations"], 1)
        seen = []
        with patch.object(brain, "ollama_chat", side_effect=self.scripted_chat([calls[0]], seen)):
            result = brain.converse(self.config, "Remember my cats", self.opts(text=None))
        self.assertNotIn("Has two cats", seen[0][0][0]["content"], "a voice from the room is nobody in particular")
        self.assertIn("[error] remember: You do not recognize", result["actions"][0]["result"])


class SwitchTests(unittest.TestCase):
    def test_learning_and_places_are_switched_and_named_per_camera(self):
        from opticnerve.config import Config

        with temp_home({"OPTICNERVE_PLACE": "Miami"}) as home:
            (home / "cameras.json").write_text(
                json.dumps({"office": {"host": "192.0.2.11", "learn_from_talk": False}, "bad": {"learn_from_talk": "no"}}),
                encoding="utf-8",
            )
            here = Config.load("")
            self.assertEqual((here.place, here.learn_from_talk), ("miami", True))
            self.assertFalse(Config.load("office").learn_from_talk)
            with self.assertRaisesRegex(ConfigError, "learn_from_talk in camera profile 'bad'"):
                Config.load("bad")
        with temp_home({"OPTICNERVE_LEARN_FROM_TALK": "false", "OPTICNERVE_PLACE": "casa mía"}):
            with self.assertRaisesRegex(ConfigError, "letters, digits"):
                Config.load("")
        with temp_home():
            owner = enroll("Jordi", "owner")
            member = enroll("Ana")
            audience = Audience("home", "", (owner,))
            self.assertTrue(memory.learns(CONFIG, audience))
            self.assertFalse(memory.learns(SimpleNamespace(learn_from_talk=False), audience))
            self.assertFalse(memory.learns(CONFIG, Audience("home", "", (member,))), "a member keeps only what they ask")
            self.assertFalse(memory.learns(CONFIG, Audience("home", "", (owner,), 1)))


if __name__ == "__main__":
    unittest.main()
