import argparse
import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch

from opticnerve import people
from opticnerve.commands import panel
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.panel import devices
from opticnerve.panel.control import PanelError

from .helpers import here_now, temp_home


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(temp_home({"OPTICNERVE_PANEL_ADDRESS": "127.0.0.1"}))
        self.owner = people.panel_owner("Sam", here_now())

    def test_one_invitation_pairs_only_one_browser_and_only_hashes_are_stored(self):
        code, _ = devices.invite(self.owner.id, "Phone", "home")

        def take():
            try:
                return devices.pair(code, "127.0.0.1", "home")
            except devices.AccessError:
                return None

        store = self.folder / "panel" / "devices.json"
        self.assertNotIn(code, store.read_text())
        with ThreadPoolExecutor(2) as pool:
            results = [result for result in pool.map(lambda _: take(), range(2)) if result]
        self.assertEqual(len(results), 1)
        token, device, viewer = results[0]
        self.assertNotIn(token, store.read_text())
        self.assertEqual(viewer.person_id, self.owner.id)
        # The owner belongs to every place, but this browser was paired for one.
        with self.assertRaises(devices.AccessError):
            devices.authenticate(token, "cabin")
        devices.revoke(device["id"], "home")
        with self.assertRaises(devices.AccessError):
            devices.authenticate(token, "home")

    def test_expiry_and_address_specific_attempt_budget(self):
        with patch.object(devices.time, "time", return_value=1000):
            code, expires = devices.invite(self.owner.id, "Tablet", "home")
        with patch.object(devices.time, "time", return_value=expires):
            with self.assertRaises(devices.AccessError):
                devices.pair(code, "client-a", "home")
            for _ in range(devices.MAX_TRIES - 1):
                with self.assertRaises(devices.AccessError):
                    devices.pair("incorrect", "client-a", "home")
            valid, _ = devices.invite(self.owner.id, "Phone", "home")
            with self.assertRaisesRegex(PanelError, "Too many"):
                devices.pair(valid, "client-a", "home")
            devices.pair(valid, "client-b", "home")
        with patch.object(devices.time, "time", return_value=expires + devices.CODE_SECONDS):
            code, _ = devices.invite(self.owner.id, "Tablet", "home")
            devices.pair(code, "client-a", "home")

    def test_deleting_the_person_cancels_invitations_and_sessions_even_after_reenrollment(self):
        code, _ = devices.invite(self.owner.id, "Phone", "home")
        token, _, _ = devices.pair(code, "local", "home")
        spare, _ = devices.invite(self.owner.id, "Tablet", "home")
        people.delete_person(self.owner.id)
        people.panel_owner(self.owner.name, here_now())
        self.assertFalse(devices.valid_code(spare, "home"))
        with self.assertRaises(devices.AccessError):
            devices.authenticate(token, "home")

    def test_cli_pair_list_and_revoke(self):
        parser = argparse.ArgumentParser()
        panel.register(parser.add_subparsers())
        config = Config.load()
        output = io.StringIO()
        with redirect_stdout(output):
            args = parser.parse_args(["panel", "pair", "--owner", "Sam", "--label", "My phone"])
            args.handler(config, args)
        url = next(line.removeprefix("Open ") for line in output.getvalue().splitlines() if line.startswith("Open "))
        self.assertTrue(url.startswith("https://127.0.0.1:8470/pair#"))
        token, device, _ = devices.pair(url.split("#")[1], "local", config.place)
        with redirect_stdout(io.StringIO()) as listing:
            args = parser.parse_args(["panel", "devices"])
            args.handler(config, args)
        self.assertIn("My phone", listing.getvalue())
        self.assertNotIn(token, listing.getvalue())
        with redirect_stdout(io.StringIO()):
            args = parser.parse_args(["panel", "revoke", device["id"]])
            args.handler(config, args)
        with self.assertRaises(devices.AccessError):
            devices.authenticate(token, config.place)
        self.assertEqual(people.people_at("home"), [])
        with self.assertRaises(ConfigError):
            people.panel_owner("Someone Else", here_now())
