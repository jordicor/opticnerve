import contextlib
import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from opticnerve import paths, pin, secret_store
from opticnerve.cli import main
from opticnerve.config import Config
from opticnerve.envfile import read_env_file, remove_env_keys
from opticnerve.errors import ConfigError
from opticnerve.secret_store import SECRET_NAMES

from .helpers import CAMERA_ENV, FakeKeyring, temp_home
from .test_setup import CAMERA_SECRET, CLOUD_SECRET, write_secret
from .test_setup import run_cli as run_setup

OFFICE = {"host": "192.0.2.20", "user": "office-user"}


def write_env(home, *lines: str) -> None:
    (home / ".env").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_cameras(home, cameras: dict) -> None:
    (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")


def read_cameras(home) -> dict:
    return json.loads((home / "cameras.json").read_text(encoding="utf-8"))


def run_cli(argv, typed=None, tty=True):
    stdout, stderr = io.StringIO(), io.StringIO()
    terminal = MagicMock(**{"isatty.return_value": tty})
    with (
        patch("opticnerve.commands.secrets.sys.stdin", terminal),
        patch("opticnerve.commands.secrets.getpass.getpass", return_value=typed or "") as asked,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        exit_code = main(argv)
    return exit_code, stdout.getvalue(), stderr.getvalue(), asked


def system_backend(module: str, **attributes):
    return type("Keyring", (), {"__module__": module, **attributes})()


class StoreChoiceTests(unittest.TestCase):
    def test_the_file_store_is_the_default_and_the_env_file_or_the_environment_picks_another(self):
        with temp_home() as home:
            self.assertEqual(secret_store.selected_store(), "file")
            write_env(home, "OPTICNERVE_SECRET_STORE=keyring")
            self.assertEqual(secret_store.selected_store(), "keyring")
            with patch.dict(os.environ, {"OPTICNERVE_SECRET_STORE": " File "}):
                self.assertEqual(secret_store.selected_store(), "file")
            write_env(home, "OPTICNERVE_SECRET_STORE=vault")
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_SECRET_STORE must be one of: file, keyring"):
                secret_store.selected_store()

    def test_only_a_store_of_the_operating_system_counts_as_a_keyring(self):
        for module in ("keyring.backends.Windows", "keyring.backends.macOS", "keyring.backends.SecretService"):
            self.assertTrue(secret_store._is_system_backend(system_backend(module)), module)
        # No keyring at all, the do-nothing one, and a third-party plain-text file.
        for module in ("keyring.backends.fail", "keyring.backends.null", "keyrings.alt.file"):
            self.assertFalse(secret_store._is_system_backend(system_backend(module)), module)
        real = system_backend("keyring.backends.SecretService")
        plain = system_backend("keyrings.alt.file")
        self.assertTrue(secret_store._is_system_backend(system_backend("keyring.backends.chainer", backends=[real, real])))
        self.assertFalse(secret_store._is_system_backend(system_backend("keyring.backends.chainer", backends=[real, plain])))
        self.assertFalse(secret_store._is_system_backend(system_backend("keyring.backends.chainer", backends=[])))

    def test_entries_belong_to_one_bridge_home(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring):
            secret_store.save("OPENAI_API_KEY", "first-home-key", "keyring")
        with temp_home(keyring=keyring):
            self.assertEqual(secret_store.stored("OPENAI_API_KEY", "keyring"), "")
            secret_store.save("OPENAI_API_KEY", "second-home-key", "keyring")
        self.assertEqual(sorted(keyring.entries.values()), ["first-home-key", "second-home-key"])


class ReaderTests(unittest.TestCase):
    def test_the_file_store_reads_the_env_file_as_before(self):
        with temp_home() as home:
            write_env(
                home,
                "OPTICNERVE_HOST=192.0.2.10",
                "OPTICNERVE_CAMERA_USER=u",
                "OPTICNERVE_CAMERA_PASSWORD='cam pass'",
                "OPENAI_API_KEY=sk-1",
            )
            config = Config.load()
        self.assertEqual((config.camera_password, config.openai_api_key, config.mind_api_key), ("cam pass", "sk-1", ""))

    def test_the_keyring_store_gives_every_secret(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(home, "OPTICNERVE_SECRET_STORE=keyring", "OPTICNERVE_HOST=192.0.2.10", "OPTICNERVE_CAMERA_USER=u")
            saved = []
            for name in SECRET_NAMES:
                # The owner's PIN is kept as its hash, and only a hash loads.
                value = pin.hash_pin("4721", iterations=1000) if name == pin.PIN_SECRET else f"value-of-{name}"
                saved.append(value.replace("AURVEK_DEVICE_TOKEN", "avd"))
                secret_store.save(name, saved[-1])
            config = Config.load()
            config.require_camera()
            # The PIN hash is read from the store where it is needed, never by Config.
            self.assertTrue(pin.matches("4721", pin.current()))
        self.assertEqual(config.camera_password, "value-of-OPTICNERVE_CAMERA_PASSWORD")
        self.assertEqual(config.tapo_cloud_password, "value-of-OPTICNERVE_CLOUD_PASSWORD")
        self.assertEqual(config.mind_api_key, "value-of-OPTICNERVE_MIND_API_KEY")
        unmasked = [value for value in saved if value not in config.secret_values()]
        self.assertEqual(unmasked, [saved[SECRET_NAMES.index(pin.PIN_SECRET)]], "every secret but the PIN hash is masked")

    def test_the_process_environment_wins_over_the_keyring(self):
        keyring = FakeKeyring()
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring", "OPENAI_API_KEY": "from-environment"}, keyring):
            secret_store.save("OPENAI_API_KEY", "from-keyring")
            secret_store.save("GEMINI_API_KEY", "gemini-from-keyring")
            config = Config.load()
        self.assertEqual((config.openai_api_key, config.gemini_api_key), ("from-environment", "gemini-from-keyring"))

    def test_a_secret_left_in_the_env_file_is_an_error_that_says_how_to_move_it(self):
        with temp_home(keyring=FakeKeyring()) as home:
            write_env(home, "OPTICNERVE_SECRET_STORE=keyring", "OPENAI_API_KEY=sk-left-behind", "OPTICNERVE_CLOUD_PASSWORD=")
            with self.assertRaisesRegex(ConfigError, "secrets move --to keyring") as caught:
                Config.load()
        self.assertIn("OPENAI_API_KEY in ", str(caught.exception))
        self.assertNotIn("OPTICNERVE_CLOUD_PASSWORD", str(caught.exception))  # An empty line holds nothing.
        self.assertNotIn("sk-left-behind", str(caught.exception))

    def test_without_a_keyring_the_keyring_store_fails_and_never_reads_a_file_instead(self):
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring"}) as home:
            write_secret(home, "camera.pass.txt", "plain-on-disk")
            with self.assertRaisesRegex(ConfigError, "No operating-system keyring answers"):
                Config.load()

    def test_a_missing_keyring_package_names_the_extra(self):
        with patch.dict("sys.modules", {"keyring": None}):
            with self.assertRaisesRegex(ConfigError, "uv sync --inexact --extra keyring"):
                secret_store.system_keyring()


class CameraProfilePasswordTests(unittest.TestCase):
    def test_a_profile_uses_its_own_keyring_entry_then_the_default_cameras(self):
        keyring = FakeKeyring()
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring"}, keyring) as home:
            write_cameras(home, {"office": OFFICE, "garage": {"host": "192.0.2.30", "user": "g"}})
            secret_store.save("OPTICNERVE_CAMERA_PASSWORD", "default-pass")
            secret_store.save(secret_store.profile_secret_name("office"), "office-pass")
            self.assertEqual(Config.load("office").camera_password, "office-pass")
            self.assertEqual(Config.load("garage").camera_password, "default-pass")
            self.assertEqual(Config.load().camera_password, "default-pass")

    def test_a_password_file_still_works_in_both_stores(self):
        for store, keyring in (("file", None), ("keyring", FakeKeyring())):
            with self.subTest(store=store), temp_home({"OPTICNERVE_SECRET_STORE": store}, keyring) as home:
                write_secret(home, "office.pass.txt", "office-file-pass")
                write_cameras(home, {"office": {**OFFICE, "password_file": "office.pass.txt"}})
                self.assertEqual(Config.load("office").camera_password, "office-file-pass")

    def test_a_password_written_inside_cameras_json_is_refused(self):
        with temp_home() as home:
            write_cameras(home, {"office": {**OFFICE, "password": "inline-pass"}})
            with self.assertRaisesRegex(ConfigError, "Passwords do not go in that file") as caught:
                Config.load("office")
            self.assertNotIn("inline-pass", str(caught.exception))
            listed = io.StringIO()
            with contextlib.redirect_stdout(listed):
                self.assertEqual(main(["camera-list"]), 0)
            self.assertNotIn("inline-pass", listed.getvalue())
            self.assertNotIn('"password"', listed.getvalue())


class SingleSecretTests(unittest.TestCase):
    def test_save_read_and_forget_in_the_file_store(self):
        with temp_home() as home:
            write_env(home, "# mine", "OPTICNERVE_HOST=192.0.2.10")
            secret_store.save("OPENAI_API_KEY", "sk file")
            self.assertEqual(secret_store.stored("OPENAI_API_KEY"), "sk file")
            self.assertEqual(read_env_file(home / ".env"), {"OPTICNERVE_HOST": "192.0.2.10", "OPENAI_API_KEY": "sk file"})
            self.assertTrue(secret_store.forget("OPENAI_API_KEY"))
            self.assertFalse(secret_store.forget("OPENAI_API_KEY"))
            self.assertEqual((home / ".env").read_text(encoding="utf-8"), "# mine\nOPTICNERVE_HOST=192.0.2.10\n")

    def test_save_read_and_forget_in_the_keyring_store(self):
        keyring = FakeKeyring()
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring"}, keyring) as home:
            secret_store.save("OPENAI_API_KEY", "sk keyring")
            self.assertEqual(secret_store.stored("OPENAI_API_KEY"), "sk keyring")
            self.assertFalse((home / ".env").exists())
            self.assertTrue(secret_store.forget("OPENAI_API_KEY"))
            self.assertFalse(secret_store.forget("OPENAI_API_KEY"))
            self.assertEqual(keyring.entries, {})

    def test_an_empty_value_and_a_profile_entry_in_the_file_store_are_refused(self):
        with temp_home():
            with self.assertRaisesRegex(ConfigError, "cannot be empty"):
                secret_store.save("OPENAI_API_KEY", "")
            with self.assertRaisesRegex(ConfigError, "password_file"):
                secret_store.save(secret_store.profile_secret_name("office"), "office-pass")
            self.assertFalse(paths.env_file().exists())

    def test_remove_env_keys_keeps_every_other_line(self):
        with temp_home() as home:
            path = home / ".env"
            path.write_bytes(b"# c\r\nA=1\r\n\r\n# about B\r\nB='two words'\r\n\r\nA=3\r\nC=4")
            self.assertEqual(remove_env_keys(path, ["A", "Z"]), ["A", "A"])
            # The blank line right above a removed key goes with it.
            self.assertEqual(path.read_bytes(), b"# c\r\n\r\n# about B\r\nB='two words'\r\nC=4")
            self.assertEqual(remove_env_keys(path, ["Z"]), [])
            self.assertEqual(remove_env_keys(home / "missing.env", ["A"]), [])


class MoveTests(unittest.TestCase):
    def test_to_the_keyring_takes_the_env_lines_and_the_profile_password_files(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(
                home,
                "# mine",
                "OPTICNERVE_HOST=192.0.2.10",
                "OPTICNERVE_CAMERA_USER=u",
                "OPTICNERVE_CAMERA_PASSWORD='cam pass'",
                "OPENAI_API_KEY=sk-1",
                "OPTICNERVE_CLOUD_PASSWORD=",
            )
            write_secret(home, "office.pass.txt", "office-pass")
            write_cameras(home, {"_note": "kept", "office": {**OFFICE, "password_file": "office.pass.txt"}, "garage": OFFICE})
            report = secret_store.move("keyring")
            self.assertEqual(
                read_env_file(home / ".env"),
                {"OPTICNERVE_HOST": "192.0.2.10", "OPTICNERVE_CAMERA_USER": "u", "OPTICNERVE_SECRET_STORE": "keyring"},
            )
            self.assertTrue((home / ".env").read_text(encoding="utf-8").startswith("# mine\nOPTICNERVE_HOST=192.0.2.10\n"))
            self.assertFalse((home / "office.pass.txt").exists())
            self.assertEqual(read_cameras(home), {"_note": "kept", "office": OFFICE, "garage": OFFICE})
            self.assertEqual(
                keyring.names(), ["OPENAI_API_KEY", "OPTICNERVE_CAMERA_PASSWORD", "OPTICNERVE_CAMERA_PASSWORD:office"]
            )
            self.assertEqual(
                report["moved"], ["OPTICNERVE_CAMERA_PASSWORD", "OPENAI_API_KEY", "OPTICNERVE_CAMERA_PASSWORD:office"]
            )
            self.assertEqual(report["deleted_files"], [str(home / "office.pass.txt")])
            self.assertEqual(Config.load().camera_password, "cam pass")
            self.assertEqual(Config.load("office").camera_password, "office-pass")
            self.assertEqual(Config.load("garage").camera_password, "cam pass")
        for value in ("cam pass", "sk-1", "office-pass"):
            self.assertNotIn(value, json.dumps(report))

    def test_nothing_plain_is_removed_when_the_keyring_does_not_keep_a_value(self):
        class Forgetful(FakeKeyring):
            def set_password(self, service, name, value):
                super().set_password(service, name, value[:3])

        with temp_home(keyring=Forgetful()) as home:
            write_env(home, "OPTICNERVE_CAMERA_PASSWORD=camera-pass", "OPENAI_API_KEY=sk-1")
            before = (home / ".env").read_bytes()
            with self.assertRaisesRegex(RuntimeError, "did not keep OPTICNERVE_CAMERA_PASSWORD") as caught:
                secret_store.move("keyring")
            self.assertEqual((home / ".env").read_bytes(), before)
            self.assertNotIn("camera-pass", str(caught.exception))

    def test_without_a_keyring_nothing_moves(self):
        with temp_home() as home:
            write_env(home, "OPTICNERVE_CAMERA_PASSWORD=camera-pass")
            with self.assertRaisesRegex(ConfigError, "No operating-system keyring answers"):
                secret_store.move("keyring")
            self.assertEqual(read_env_file(home / ".env"), {"OPTICNERVE_CAMERA_PASSWORD": "camera-pass"})

    def test_to_the_file_store_writes_the_env_lines_and_a_password_file_per_profile(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(home, "OPTICNERVE_SECRET_STORE=keyring", "OPTICNERVE_HOST=192.0.2.10", "OPTICNERVE_CAMERA_USER=u")
            write_cameras(home, {"office": OFFICE, "garage": OFFICE})
            secret_store.save("OPTICNERVE_CAMERA_PASSWORD", "cam pass")
            secret_store.save("DEEPGRAM_API_KEY", "dg-1")
            secret_store.save(secret_store.profile_secret_name("office"), "office-pass")
            report = secret_store.move("file")
            self.assertEqual(
                read_env_file(home / ".env"),
                {
                    "OPTICNERVE_SECRET_STORE": "file",
                    "OPTICNERVE_HOST": "192.0.2.10",
                    "OPTICNERVE_CAMERA_USER": "u",
                    "OPTICNERVE_CAMERA_PASSWORD": "cam pass",
                    "DEEPGRAM_API_KEY": "dg-1",
                },
            )
            self.assertEqual(read_cameras(home), {"office": {**OFFICE, "password_file": "office.pass.txt"}, "garage": OFFICE})
            self.assertEqual((home / "office.pass.txt").read_text(encoding="utf-8"), "office-pass")
            self.assertEqual(keyring.entries, {})
            self.assertEqual(
                report["moved"], ["OPTICNERVE_CAMERA_PASSWORD", "DEEPGRAM_API_KEY", "OPTICNERVE_CAMERA_PASSWORD:office"]
            )
            self.assertEqual(report["written_files"], [str(home / "office.pass.txt")])
            self.assertEqual(Config.load("office").camera_password, "office-pass")
            self.assertEqual(Config.load("garage").camera_password, "cam pass")
            if os.name == "posix":
                self.assertEqual((home / "office.pass.txt").stat().st_mode & 0o777, 0o600)

    def test_there_and_back_again_ends_where_it_started(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(
                home,
                "OPTICNERVE_HOST=192.0.2.10",
                "OPTICNERVE_CAMERA_USER=u",
                "OPTICNERVE_CAMERA_PASSWORD='cam #pass'",
                "XAI_API_KEY=xai-1",
            )
            secret_store.move("keyring")
            secret_store.move("file")
            values = read_env_file(home / ".env")
            self.assertEqual(keyring.entries, {})
        self.assertEqual(
            values,
            {
                "OPTICNERVE_HOST": "192.0.2.10",
                "OPTICNERVE_CAMERA_USER": "u",
                "OPTICNERVE_SECRET_STORE": "file",
                "OPTICNERVE_CAMERA_PASSWORD": "cam #pass",
                "XAI_API_KEY": "xai-1",
            },
        )


class SecretsCommandTests(unittest.TestCase):
    def test_show_says_where_each_secret_is_and_never_its_value(self):
        keyring = FakeKeyring()
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring", "GEMINI_API_KEY": "gemini-in-env"}, keyring) as home:
            write_secret(home, "garage.pass.txt", "garage-pass")
            write_cameras(home, {"office": OFFICE, "garage": {**OFFICE, "password_file": "garage.pass.txt"}, "attic": OFFICE})
            secret_store.save("OPTICNERVE_CAMERA_PASSWORD", "camera-pass")
            secret_store.save(secret_store.profile_secret_name("office"), "office-pass")
            exit_code, stdout, stderr, _asked = run_cli(["secrets", "show"])
        self.assertEqual(exit_code, 0, stderr)
        report = json.loads(stdout)
        self.assertEqual(report["store"], "keyring")
        self.assertEqual(report["secrets"]["OPTICNERVE_CAMERA_PASSWORD"], "keyring")
        self.assertEqual(report["secrets"]["GEMINI_API_KEY"], "environment")
        self.assertEqual(report["secrets"]["OPENAI_API_KEY"], "")
        self.assertEqual(
            report["camera_profiles"],
            {"office": "keyring", "garage": "password_file garage.pass.txt", "attic": "the same as OPTICNERVE_CAMERA_PASSWORD"},
        )
        self.assertTrue(report["keyring_service"].startswith("opticnerve:"))
        for value in ("camera-pass", "office-pass", "garage-pass", "gemini-in-env"):
            self.assertNotIn(value, stdout + stderr)

    def test_show_in_the_file_store(self):
        with temp_home() as home:
            write_env(home, "OPTICNERVE_CAMERA_PASSWORD=camera-pass")
            exit_code, stdout, _stderr, _asked = run_cli(["secrets", "show"])
        self.assertEqual(exit_code, 0)
        report = json.loads(stdout)
        self.assertEqual((report["store"], report["secrets"]["OPTICNERVE_CAMERA_PASSWORD"]), ("file", ".env"))
        self.assertNotIn("keyring_service", report)
        self.assertNotIn("camera-pass", stdout)

    def test_set_types_the_value_hidden_or_reads_a_file(self):
        keyring = FakeKeyring()
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring"}, keyring) as home:
            typed = run_cli(["secrets", "set", "OPENAI_API_KEY"], typed="  sk-typed  ")
            self.assertEqual(secret_store.stored("OPENAI_API_KEY"), "sk-typed")
            from_file = run_cli(
                ["secrets", "set", "OPTICNERVE_CLOUD_PASSWORD", "--file", write_secret(home, "c.txt", "cloud pass")], tty=False
            )
            self.assertEqual(secret_store.stored("OPTICNERVE_CLOUD_PASSWORD"), "cloud pass")
        self.assertEqual(typed[0], 0, typed[2])
        self.assertEqual(json.loads(typed[1]), {"saved": "OPENAI_API_KEY", "store": "keyring"})
        typed[3].assert_called_once()
        self.assertEqual(from_file[0], 0, from_file[2])
        from_file[3].assert_not_called()
        for output in (typed, from_file):
            self.assertNotIn("sk-typed", output[1] + output[2])
            self.assertNotIn("cloud pass", output[1] + output[2])

    def test_set_refuses_what_it_cannot_do(self):
        with temp_home() as home:
            write_cameras(home, {"office": OFFICE})
            unknown = run_cli(["secrets", "set", "OPTICNERVE_HOST"], typed="x")
            no_terminal = run_cli(["secrets", "set", "OPENAI_API_KEY"], tty=False)
            empty = run_cli(["secrets", "set", "OPENAI_API_KEY"], typed="   ")
            profile_in_file_store = run_cli(
                ["--camera", "office", "secrets", "set", "OPTICNERVE_CAMERA_PASSWORD"], typed="office-pass"
            )
            self.assertFalse(paths.env_file().exists())
        self.assertEqual([result[0] for result in (unknown, no_terminal, empty, profile_in_file_store)], [2, 2, 2, 2])
        self.assertIn("Unknown secret 'OPTICNERVE_HOST'", unknown[2])
        self.assertIn("--file", no_terminal[2])
        self.assertIn("cannot be empty", empty[2])
        self.assertIn("password_file", profile_in_file_store[2])
        self.assertNotIn("office-pass", profile_in_file_store[1] + profile_in_file_store[2])

    def test_a_camera_profile_gets_its_own_password(self):
        keyring = FakeKeyring()
        with temp_home({"OPTICNERVE_SECRET_STORE": "keyring"}, keyring) as home:
            write_cameras(home, {"office": OFFICE})
            saved = run_cli(["--camera", "office", "secrets", "set", "OPTICNERVE_CAMERA_PASSWORD"], typed="office-pass")
            self.assertEqual(Config.load("office").camera_password, "office-pass")
            other_secret = run_cli(["--camera", "office", "secrets", "set", "OPENAI_API_KEY"], typed="sk-1")
            unknown_profile = run_cli(["--camera", "attic", "secrets", "set", "OPTICNERVE_CAMERA_PASSWORD"], typed="x")
            deleted = run_cli(["--camera", "office", "secrets", "delete", "OPTICNERVE_CAMERA_PASSWORD"])
        self.assertEqual(json.loads(saved[1])["saved"], "OPTICNERVE_CAMERA_PASSWORD:office")
        self.assertEqual(other_secret[0], 2)
        self.assertIn("--camera only goes with OPTICNERVE_CAMERA_PASSWORD", other_secret[2])
        self.assertEqual(unknown_profile[0], 2)
        self.assertIn("Unknown camera profile: attic", unknown_profile[2])
        self.assertEqual(
            json.loads(deleted[1]), {"deleted": True, "name": "OPTICNERVE_CAMERA_PASSWORD:office", "store": "keyring"}
        )
        self.assertEqual(keyring.entries, {})

    def test_move_prints_what_moved_without_values(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(home, "OPTICNERVE_CAMERA_PASSWORD=camera-pass")
            exit_code, stdout, stderr, _asked = run_cli(["secrets", "move", "--to", "keyring"])
            self.assertEqual(secret_store.selected_store(), "keyring")
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(json.loads(stdout), {"store": "keyring", "moved": ["OPTICNERVE_CAMERA_PASSWORD"], "deleted_files": []})
        self.assertNotIn("camera-pass", stdout + stderr)


class SetupStoreTests(unittest.TestCase):
    ARGV = ["setup", "--non-interactive", "--host", "192.0.2.10", "--user", "camuser", "--no-test"]

    def test_setup_puts_the_passwords_in_the_keyring_and_takes_the_other_secrets_along(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(
                home, "# mine", "OPTICNERVE_LANGUAGE=es", "ELEVENLABS_API_KEY=keep-me", "OPTICNERVE_CAMERA_PASSWORD=old-pass"
            )
            argv = self.ARGV + ["--secret-store", "keyring", "--password-file", write_secret(home, "cam.txt", CAMERA_SECRET)]
            argv += ["--cloud-password-file", write_secret(home, "cloud.txt", CLOUD_SECRET)]
            exit_code, stdout, stderr = run_setup(argv, stdin_tty=False)
            values = read_env_file(home / ".env")
            config = Config.load()
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(
            values,
            {
                "OPTICNERVE_LANGUAGE": "es",
                "OPTICNERVE_HOST": "192.0.2.10",
                "OPTICNERVE_CAMERA_USER": "camuser",
                "OPTICNERVE_PERSONA": "kawaii",
                "OPTICNERVE_PET_NAME": "",
                "OPTICNERVE_SECRET_STORE": "keyring",
            },
        )
        self.assertEqual(keyring.names(), ["ELEVENLABS_API_KEY", "OPTICNERVE_CAMERA_PASSWORD", "OPTICNERVE_CLOUD_PASSWORD"])
        self.assertEqual(
            (config.camera_password, config.tapo_cloud_password, config.elevenlabs_api_key),
            (CAMERA_SECRET, CLOUD_SECRET, "keep-me"),
        )
        self.assertIn("OPTICNERVE_CAMERA_PASSWORD=*** (hidden, in the operating system's keyring)", stdout)
        self.assertIn("Moved to the keyring store: ELEVENLABS_API_KEY, OPTICNERVE_CAMERA_PASSWORD", stdout)
        for secret in (CAMERA_SECRET, CLOUD_SECRET, "keep-me", "old-pass"):
            self.assertNotIn(secret, stdout + stderr)

    def test_setup_keeps_the_store_already_chosen(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(home, "OPTICNERVE_SECRET_STORE=keyring")
            exit_code, _stdout, stderr = run_setup(
                self.ARGV + ["--password-file", write_secret(home, "cam.txt", CAMERA_SECRET)], stdin_tty=False
            )
            self.assertEqual(secret_store.selected_store(), "keyring")
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(keyring.names(), ["OPTICNERVE_CAMERA_PASSWORD"])

    def test_setup_into_a_keyring_that_does_not_answer_writes_nothing(self):
        with temp_home() as home:
            argv = self.ARGV + ["--secret-store", "keyring", "--password-file", write_secret(home, "cam.txt", CAMERA_SECRET)]
            exit_code, _stdout, stderr = run_setup(argv, stdin_tty=False)
            self.assertFalse(paths.env_file().exists())
        self.assertEqual(exit_code, 2)
        self.assertIn("No operating-system keyring answers", stderr)

    def test_setup_back_to_the_file_store_empties_the_keyring(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring) as home:
            write_env(home, "OPTICNERVE_SECRET_STORE=keyring")
            secret_store.save("OPENAI_API_KEY", "sk-1")
            argv = self.ARGV + ["--secret-store", "file", "--password-file", write_secret(home, "cam.txt", CAMERA_SECRET)]
            exit_code, _stdout, stderr = run_setup(argv, stdin_tty=False)
            values = read_env_file(home / ".env")
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(keyring.entries, {})
        self.assertEqual(
            (values["OPTICNERVE_SECRET_STORE"], values["OPENAI_API_KEY"], values["OPTICNERVE_CAMERA_PASSWORD"]),
            ("file", "sk-1", CAMERA_SECRET),
        )


class ErrorMaskingTests(unittest.TestCase):
    def run_failing(self, argv):
        stderr = io.StringIO()
        failure = RuntimeError("the provider said: invalid key sk-secret-123 for cloud%20pass")
        env = {**CAMERA_ENV, "OPENAI_API_KEY": "sk-secret-123", "OPTICNERVE_CLOUD_PASSWORD": "cloud pass"}
        with temp_home(env), patch("opticnerve.commands.go2rtc.status", side_effect=failure):
            with contextlib.redirect_stderr(stderr):
                exit_code = main(argv)
        return exit_code, stderr.getvalue()

    def test_an_error_never_prints_a_configured_secret(self):
        exit_code, stderr = self.run_failing(["go2rtc", "status"])
        self.assertEqual(exit_code, 1)
        self.assertEqual(stderr, "error: the provider said: invalid key *** for ***\n")

    def test_the_debug_traceback_is_masked_too(self):
        exit_code, stderr = self.run_failing(["--debug", "go2rtc", "status"])
        self.assertEqual(exit_code, 1)
        self.assertIn("Traceback (most recent call last)", stderr)
        self.assertIn("RuntimeError: the provider said: invalid key *** for ***", stderr)
        self.assertNotIn("sk-secret-123", stderr)
        self.assertNotIn("cloud%20pass", stderr)


if __name__ == "__main__":
    unittest.main()
