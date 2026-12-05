import unittest
from types import SimpleNamespace

from opticnerve.ai_json import parse_ai_json
from opticnerve.memory import _ask
from opticnerve.mind.loop import DecisionError, parse_decision
from opticnerve.mind.panorama import parse_objects
from opticnerve.mind.seek import SeekError, parse_seek
from opticnerve.talk import TalkMemory

from .helpers import here_now, temp_home


def brain(reply):
    return SimpleNamespace(think=lambda instructions, prompt: reply)


class AIJsonTests(unittest.TestCase):
    def test_model_wrapping_and_repair_preserve_quoted_content(self):
        raw = 'Here is the result:\n```json\n{text: "He said "hello".",}\n```'
        self.assertEqual(parse_ai_json(raw), {"text": 'He said "hello".'})
        self.assertEqual(parse_ai_json("Here: [{'name': 'lamp',},]"), [{"name": "lamp"}])
        self.assertEqual(parse_seek('{"person": 1}\nI could say more...', 2), 1)

    def test_incomplete_ambiguous_and_non_json_replies_fail(self):
        for raw in ('{"summary": "cut', '{"a": 1, "a": 2}', "not JSON", "42", None):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_ai_json(raw)

    def test_all_five_consumers_use_the_same_repair_policy(self):
        self.assertEqual(_ask(brain("Result: {merge: [], archive: [],}"), "", {}), {"merge": [], "archive": []})
        self.assertEqual(parse_decision("Result: {action: {type: 'rest'},}").action, {"type": "rest"})
        self.assertEqual(parse_objects("Result: [{label: 'Lamp', box_2d: [0, 0, 100, 100],},]")[0]["label"], "lamp")
        self.assertEqual(parse_seek("Result: {person: 1,}", 2), 1)
        with temp_home():
            talk = TalkMemory(here_now, "home")
            talk.add("test", [(here_now().isoformat(), "user", 'I said "hello".')])
            state = talk.consolidate(brain('{summary: "They said "hello".", topic: null, parked: [],}'), "English")
            self.assertEqual(state["summary"], 'They said "hello".')
            self.assertEqual(state["consolidated_through"], 1)

    def test_clean_syntax_does_not_bypass_domain_validation(self):
        with self.assertRaises(ValueError):
            _ask(brain("{merge: [],}"), "", {})
        with self.assertRaises(DecisionError):
            parse_decision("{action: {type: 'dance'},}")
        with self.assertRaises(ValueError):
            parse_objects("{label: 'lamp',}")
        with self.assertRaises(SeekError):
            parse_seek("{person: true,}", 2)

    def test_multiple_drafts_are_not_silently_reduced_to_the_first_action(self):
        first = '{"action": {"type": "sound", "name": "chirp"}}'
        second = '{"action": {"type": "rest"}}'
        for raw in (f"{first} Correction: {second}", f"```json\n{first}\n```\n```json\n{second}\n```", f"{first}\n{{"):
            with self.subTest(raw=raw), self.assertRaises(DecisionError):
                parse_decision(raw)
        self.assertEqual(parse_ai_json('{"text": "Use [brackets] or {braces}."}')["text"], "Use [brackets] or {braces}.")

    def test_non_finite_numbers_cannot_become_a_valid_empty_search(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token), self.assertRaises(SeekError):
                parse_seek('{"person": ' + token + "}", 2)

    def test_a_failed_summary_keeps_its_lines_for_a_later_valid_answer(self):
        with temp_home():
            talk = TalkMemory(here_now, "home")
            talk.add("test", [(here_now().isoformat(), "user", "Remember this conversation.")])
            for raw in ('{summary: "cut', "{parked: [],}"):
                with self.assertRaises(ValueError):
                    talk.consolidate(brain(raw), "English")
            state = talk.consolidate(brain("{summary: 'A complete summary', topic: null, parked: []}"), "English")
            self.assertEqual(state["consolidated_through"], 1)
            self.assertIsNone(talk.consolidate(brain("not called"), "English"))
