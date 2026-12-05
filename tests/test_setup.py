import contextlib
import io
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, patch

from dotenv import dotenv_values

from opticnerve import paths, secret_store
from opticnerve.cli import main
from opticnerve.config import Config
from opticnerve.doctor import check
from opticnerve.envfile import read_env_file, update_env_file
from opticnerve.errors import ConfigError

from .helpers import FakeKeyring, temp_home

PASSWORD_FILE_RE = re.compile(r"[\w.-]*pass[\w.-]*\.txt")
CAMERA_SECRET = "Cam-Secret 9#x"
CLOUD_SECRET = "cl'oud\\Secret 7"
OPTICNERVE_DEVICE = {
    "host": "192.0.2.50",
    "port": 2020,
    "name": "TP-IPC",
    "hardware": "C210",
    "manufacturer": None,
    "likely_tapo": True,
}
OK_CAMERA_CHECKS = [
    check("rtsp-port", "ok", "192.0.2.50:554 accepts connections"),
    check("onvif-port", "ok", "192.0.2.50:2020 accepts connections"),
    check("rtsp", "ok", "stream1: video h264 2304x1296"),
    check("onvif", "ok", "ONVIF media profile profile_1 with PTZ service"),
]


def run_cli(argv: List[str], stdin_tty: bool = True):
    stdout, stderr = io.StringIO(), io.StringIO()
    terminal = MagicMock(**{"isatty.return_value": stdin_tty})
    with patch("opticnerve.setup_wizard.sys.stdin", terminal):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(argv)
    return exit_code, stdout.getvalue(), stderr.getvalue()


def write_secret(directory: Path, name: str, value: str) -> str:
    path = directory / name
    path.write_text(value + "\n", encoding="utf-8")
    return str(path)


class EnvFileTests(unittest.TestCase):
    def test_preserves_comments_replaces_in_place_and_appends(self):
        with temp_home() as home:
            path = home / ".env"
            path.write_text(
                "# Camera\nOPTICNERVE_HOST=192.0.2.1\n\n# Keep me\nELEVENLABS_API_KEY=abc\nOPTICNERVE_LANGUAGE=en\n",
                encoding="utf-8",
            )
            update_env_file(path, {"OPTICNERVE_LANGUAGE": "es", "OPTICNERVE_HOST": "192.0.2.10", "OPTICNERVE_PET_NAME": "Mochi"})
            text = path.read_text(encoding="utf-8")
        self.assertEqual(
            text,
            "# Camera\nOPTICNERVE_HOST=192.0.2.10\n\n# Keep me\nELEVENLABS_API_KEY=abc\nOPTICNERVE_LANGUAGE=es\nOPTICNERVE_PET_NAME=Mochi\n",
        )

    def test_quotes_values_that_need_it_and_reads_them_back_unchanged(self):
        values = {
            "PLAIN": "abc-123_x.y:z/@%+,",
            "SPACES": "two words",
            "HASH": "pa#ss # not a comment",
            "QUOTES": 'it\'s "quoted"',
            "BACKSLASH": "C:\\path\\ends\\",
            "DOLLAR": "$HOME stays",
            "EQUALS": "a=b",
            "EMPTY": "",
            "UNICODE": "Ñandú",
            "LEADING": "  padded",
        }
        with temp_home() as home:
            path = home / ".env"
            update_env_file(path, values)
            self.assertEqual(read_env_file(path), values)
            self.assertEqual(dict(dotenv_values(path)), values)
            raw = path.read_text(encoding="utf-8")
        self.assertIn("PLAIN=abc-123_x.y:z/@%+,\n", raw)
        self.assertIn("SPACES='two words'\n", raw)

    def test_rejects_values_the_env_loader_would_change(self):
        with temp_home() as home:
            path = home / ".env"
            for value in ("${HOME}", "line\nbreak"):
                with self.assertRaises(ConfigError):
                    update_env_file(path, {"OPTICNERVE_CAMERA_PASSWORD": value})
            with self.assertRaises(ConfigError):
                update_env_file(path, {"BAD KEY": "x"})
            self.assertFalse(path.exists())

    def test_creates_parent_directories_and_header_only_for_new_files(self):
        with temp_home() as home:
            path = home / "nested" / "dir" / ".env"
            update_env_file(path, {"A": "1"}, new_file_header="# header\n")
            update_env_file(path, {"B": "2"}, new_file_header="# other header\n")
            self.assertEqual(path.read_text(encoding="utf-8"), "# header\nA=1\nB=2\n")

    def test_keeps_windows_line_endings_and_replaces_duplicates(self):
        with temp_home() as home:
            path = home / ".env"
            path.write_bytes(b"# c\r\nA=1\r\nA=2")
            update_env_file(path, {"A": "3", "B": "4"})
            self.assertEqual(path.read_bytes(), b"# c\r\nA=3\r\nA=3\r\nB=4\r\n")

    def test_missing_file_reads_as_empty(self):
        with temp_home() as home:
            self.assertEqual(read_env_file(home / ".env"), {})

    @unittest.skipUnless(os.name == "posix", "file modes are POSIX-only")
    def test_file_is_private_on_posix(self):
        with temp_home() as home:
            path = update_env_file(home / ".env", {"A": "1"})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)


class NonInteractiveSetupTests(unittest.TestCase):
    def test_writes_expected_keys_and_never_prints_passwords(self):
        with temp_home() as home:
            argv = [
                "setup",
                "--non-interactive",
                "--host",
                "192.0.2.10",
                "--user",
                "camuser",
                "--password-file",
                write_secret(home, "cam.txt", CAMERA_SECRET),
                "--cloud-password-file",
                write_secret(home, "cloud.txt", CLOUD_SECRET),
                "--language",
                "es",
                "--persona",
                "buddy",
                "--pet-name",
                "Nube Azul",
                "--no-test",
            ]
            exit_code, stdout, stderr = run_cli(argv, stdin_tty=False)
            values = read_env_file(paths.env_file())
            config = Config.load()
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(
            values,
            {
                "OPTICNERVE_HOST": "192.0.2.10",
                "OPTICNERVE_CAMERA_USER": "camuser",
                "OPTICNERVE_CAMERA_PASSWORD": CAMERA_SECRET,
                "OPTICNERVE_LANGUAGE": "es",
                "OPTICNERVE_PERSONA": "buddy",
                "OPTICNERVE_PET_NAME": "Nube Azul",
                "OPTICNERVE_SECRET_STORE": "file",
                "OPTICNERVE_CLOUD_PASSWORD": CLOUD_SECRET,
            },
        )
        self.assertEqual((config.camera_password, config.tapo_cloud_password), (CAMERA_SECRET, CLOUD_SECRET))
        for secret in (CAMERA_SECRET, CLOUD_SECRET, "Cam-Secret", "Secret 7"):
            self.assertNotIn(secret, stdout + stderr)
        self.assertRegex(stdout, r"OPTICNERVE_CAMERA_PASSWORD=\*\*\* \(hidden, in .*\.env\)")
        self.assertIn("opticnerve go2rtc install", stdout)

    def test_keeps_other_settings_and_defaults_to_current_values(self):
        with temp_home() as home:
            paths.env_file().write_text(
                "# mine\nOPTICNERVE_LANGUAGE=es\nOPTICNERVE_PERSONA=serious\nELEVENLABS_API_KEY=keep-me\n", encoding="utf-8"
            )
            argv = ["setup", "--non-interactive", "--host", "192.0.2.10", "--user", "u", "--password-file"]
            exit_code, stdout, stderr = run_cli(argv + [write_secret(home, "cam.txt", CAMERA_SECRET), "--no-test"])
            text = paths.env_file().read_text(encoding="utf-8")
        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(
            text.startswith("# mine\nOPTICNERVE_LANGUAGE=es\nOPTICNERVE_PERSONA=serious\nELEVENLABS_API_KEY=keep-me\n")
        )
        self.assertNotIn("OPTICNERVE_CLOUD_PASSWORD", text)
        self.assertIn("speaker needs your TP-Link account password", stdout)

    def test_missing_required_flags_is_a_config_error(self):
        with temp_home():
            exit_code, _stdout, stderr = run_cli(["setup", "--non-interactive", "--host", "192.0.2.10"])
            self.assertFalse(paths.env_file().exists())
        self.assertEqual(exit_code, 2)
        self.assertIn("--user, --password-file", stderr)

    def test_password_files_written_by_windows_powershell(self):
        with temp_home() as home:
            argv = ["setup", "--non-interactive", "--host", "192.0.2.10", "--user", "u", "--no-test", "--password-file"]
            # Windows PowerShell 5.1 'echo secret > file' writes UTF-16 with a BOM.
            utf16 = home / "utf16.txt"
            utf16.write_bytes((CAMERA_SECRET + "\r\n").encode("utf-16"))
            rejected = run_cli(argv + [str(utf16)])
            self.assertFalse(paths.env_file().exists())
            # Out-File -Encoding utf8 writes a UTF-8 BOM, which must not end up in the password.
            bom = home / "bom.txt"
            bom.write_bytes((CAMERA_SECRET + "\r\n").encode("utf-8-sig"))
            accepted = run_cli(argv + [str(bom)])
            config = Config.load()
        self.assertEqual(rejected[0], 2)
        self.assertIn("--password-file file must be saved as UTF-8 text", rejected[2])
        self.assertEqual(accepted[0], 0, accepted[2])
        self.assertEqual(config.camera_password, CAMERA_SECRET)

    def test_bad_inputs_fail_before_writing(self):
        with temp_home() as home:
            base = ["setup", "--non-interactive", "--user", "u", "--no-test"]
            missing_file = run_cli(base + ["--host", "192.0.2.10", "--password-file", str(home / "nope.txt")])
            bad_host = run_cli(base + ["--host", "rtsp://192.0.2.10", "--password-file", write_secret(home, "p.txt", "x")])
            bad_persona = run_cli(base + ["--host", "192.0.2.10", "--password-file", str(home / "p.txt"), "--persona", "pirate"])
            self.assertFalse(paths.env_file().exists())
        self.assertEqual(missing_file[0], 2)
        self.assertIn("does not exist", missing_file[2])
        self.assertEqual(bad_host[0], 2)
        self.assertIn("bare IP address", bad_host[2])
        self.assertEqual(bad_persona[0], 2)
        self.assertIn("Unknown persona", bad_persona[2])

    def test_environment_that_would_shadow_the_answers_is_refused(self):
        with temp_home({"OPTICNERVE_HOST": "192.0.2.99"}) as home:
            argv = ["setup", "--non-interactive", "--host", "192.0.2.10", "--user", "u", "--no-test", "--password-file"]
            exit_code, _stdout, stderr = run_cli(argv + [write_secret(home, "p.txt", "x")])
            self.assertFalse(paths.env_file().exists())
        self.assertEqual(exit_code, 2)
        self.assertIn("OPTICNERVE_HOST", stderr)

    def test_global_options_and_stray_flags_are_rejected(self):
        with temp_home():
            global_camera = run_cli(["--camera", "office", "setup", "--non-interactive"])
            stray = run_cli(["setup", "--host", "192.0.2.10"])
        self.assertEqual(global_camera[0], 2)
        self.assertIn("--camera", global_camera[2])
        self.assertEqual(stray[0], 2)
        self.assertIn("--non-interactive", stray[2])

    def test_connection_test_failure_sets_exit_code_and_masks_secrets(self):
        failing = OK_CAMERA_CHECKS[:2] + [
            check("rtsp", "fail", f"401 Unauthorized for {CAMERA_SECRET}", "Use the Camera Account"),
            check("onvif", "ok", "ONVIF media profile profile_1 with PTZ service"),
        ]
        with temp_home() as home:
            argv = ["setup", "--non-interactive", "--host", "192.0.2.10", "--user", "u", "--password-file"]
            with patch("opticnerve.setup_wizard.camera_live_checks", return_value=failing) as live:
                exit_code, stdout, _stderr = run_cli(argv + [write_secret(home, "p.txt", CAMERA_SECRET)])
        self.assertEqual(exit_code, 1)
        self.assertEqual(live.call_args.args[0].host, "192.0.2.10")
        self.assertIn("[FAIL] rtsp", stdout)
        self.assertIn("doctor --live", stdout)
        self.assertNotIn(CAMERA_SECRET, stdout)

    def test_connection_test_success_prints_next_steps(self):
        with temp_home() as home:
            argv = ["setup", "--non-interactive", "--host", "192.0.2.10", "--user", "u", "--password-file"]
            with patch("opticnerve.setup_wizard.camera_live_checks", return_value=OK_CAMERA_CHECKS):
                exit_code, stdout, _stderr = run_cli(argv + [write_secret(home, "p.txt", CAMERA_SECRET)])
        self.assertEqual(exit_code, 0)
        self.assertIn("[ OK ] onvif", stdout)
        for step in ("go2rtc install", "go2rtc start", "sound hello", "gesture yes"):
            self.assertIn(f"opticnerve {step}", stdout)


class PasswordFileNameTests(unittest.TestCase):
    def test_documented_password_file_names_are_git_ignored(self):
        repo = paths.PACKAGE_DIR.parent
        if shutil.which("git") is None or not (repo / ".git").exists():
            self.skipTest("needs git and a git checkout")
        sources = [repo / "AGENTS.md", repo / "README.md", repo / "opticnerve" / "setup_wizard.py"]
        names = sorted({name for path in sources for name in PASSWORD_FILE_RE.findall(path.read_text(encoding="utf-8"))})
        self.assertGreaterEqual(len(names), 2, names)
        # Read-only: --no-index checks the ignore rules without looking at the index.
        # Windows drops empty values from the native environment when patch.dict restores it.
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", *names], cwd=repo, env=os.environ.copy(), capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr or f"Git did not ignore any of {names!r}")
        self.assertEqual(sorted(result.stdout.split()), names)


class InteractiveSetupTests(unittest.TestCase):
    def run_wizard(self, answers: List[str], secrets: List[str], devices: Optional[list] = None, checks=None):
        prompts: List[Tuple[str, str]] = []

        def fake_input(prompt=""):
            prompts.append(("input", prompt))
            if not answers:
                raise EOFError
            return answers.pop(0)

        def fake_getpass(prompt=""):
            prompts.append(("getpass", prompt))
            return secrets.pop(0)

        found = {"devices": devices if devices is not None else [dict(OPTICNERVE_DEVICE)], "ignored": []}
        with (
            patch("builtins.input", side_effect=fake_input),
            patch("opticnerve.setup_wizard.getpass.getpass", side_effect=fake_getpass),
            patch("opticnerve.setup_wizard.discover", return_value=found),
            patch("opticnerve.setup_wizard.camera_live_checks", return_value=checks or OK_CAMERA_CHECKS),
        ):
            result = run_cli(["setup"])
        return result, prompts

    def test_full_interactive_run(self):
        with temp_home():
            (exit_code, stdout, stderr), prompts = self.run_wizard(
                answers=["1", "camuser", "", "fr", "es", "serious", "", ""],
                secrets=[CAMERA_SECRET, CLOUD_SECRET],
            )
            values = read_env_file(paths.env_file())
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(values["OPTICNERVE_HOST"], "192.0.2.50")
        self.assertEqual(values["OPTICNERVE_CAMERA_USER"], "camuser")
        self.assertEqual(values["OPTICNERVE_CAMERA_PASSWORD"], CAMERA_SECRET)
        self.assertEqual(values["OPTICNERVE_CLOUD_PASSWORD"], CLOUD_SECRET)
        self.assertEqual(values["OPTICNERVE_LANGUAGE"], "es")
        self.assertEqual(values["OPTICNERVE_PERSONA"], "serious")
        self.assertEqual(values["OPTICNERVE_PET_NAME"], "")
        self.assertIn("192.0.2.50", stdout)
        self.assertIn("Advanced Settings -> Camera Account", stdout)
        self.assertIn("Language must be one of", stdout)
        self.assertIn(("input", "Pet name [Lens]: "), prompts)
        self.assertNotIn("OPTICNERVE_STT_BACKEND", values)
        self.assertIn("opticnerve sound hello", stdout)
        for secret in (CAMERA_SECRET, CLOUD_SECRET):
            self.assertNotIn(secret, stdout + stderr)
            self.assertNotIn(secret, "".join(prompt for _kind, prompt in prompts))

    def test_passwords_only_go_through_getpass(self):
        with temp_home():
            _result, prompts = self.run_wizard(answers=["1", "u", "", "", "", "", ""], secrets=[CAMERA_SECRET, ""])
        password_prompts = [(kind, prompt) for kind, prompt in prompts if "password" in prompt.lower()]
        self.assertEqual([kind for kind, _prompt in password_prompts], ["getpass", "getpass"])
        self.assertIn("Camera Account password", password_prompts[0][1])
        self.assertIn("TP-Link account password", password_prompts[1][1])

    def test_rerun_keeps_current_passwords_and_manual_ip(self):
        with temp_home():
            paths.env_file().write_text(
                f"OPTICNERVE_HOST=192.0.2.10\nOPTICNERVE_CAMERA_USER=old\nOPTICNERVE_CAMERA_PASSWORD='{CAMERA_SECRET}'\n"
                "OPTICNERVE_CLOUD_PASSWORD=cloud-old\nOPTICNERVE_PET_NAME=Bolita\n",
                encoding="utf-8",
            )
            (exit_code, stdout, stderr), prompts = self.run_wizard(
                answers=["192.0.2.11", "", "", "", "", "", ""], secrets=["", ""], devices=[]
            )
            values = read_env_file(paths.env_file())
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn("No camera answered", stdout)
        self.assertEqual(values["OPTICNERVE_HOST"], "192.0.2.11")
        self.assertEqual(values["OPTICNERVE_CAMERA_USER"], "old")
        self.assertEqual(values["OPTICNERVE_CAMERA_PASSWORD"], CAMERA_SECRET)
        self.assertEqual(values["OPTICNERVE_CLOUD_PASSWORD"], "cloud-old")
        self.assertEqual(values["OPTICNERVE_PET_NAME"], "Bolita")
        self.assertIn("Enter keeps the current one", " ".join(prompt for _kind, prompt in prompts))

    def test_running_out_of_input_cancels_cleanly(self):
        with temp_home():
            (exit_code, _stdout, stderr), _prompts = self.run_wizard(answers=["1"], secrets=[])
            self.assertFalse(paths.env_file().exists())
        self.assertEqual(exit_code, 2)
        self.assertIn("--non-interactive", stderr)

    def test_without_a_terminal_points_agents_to_non_interactive(self):
        with temp_home():
            exit_code, _stdout, stderr = run_cli(["setup"], stdin_tty=False)
        self.assertEqual(exit_code, 2)
        self.assertIn("setup --non-interactive", stderr)

    def test_the_file_store_is_offered_when_this_computer_has_no_keyring(self):
        with temp_home():
            (exit_code, _stdout, stderr), prompts = self.run_wizard(
                answers=["1", "u", "", "", "", "", ""], secrets=[CAMERA_SECRET, ""]
            )
            values = read_env_file(paths.env_file())
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn(("input", "Keep them in [2]: "), prompts)
        self.assertEqual((values["OPTICNERVE_SECRET_STORE"], values["OPTICNERVE_CAMERA_PASSWORD"]), ("file", CAMERA_SECRET))

    def test_the_computers_own_store_is_offered_first_when_it_answers(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring):
            (exit_code, stdout, stderr), prompts = self.run_wizard(
                answers=["1", "camuser", "", "", "", "", ""], secrets=[CAMERA_SECRET, CLOUD_SECRET]
            )
            values = read_env_file(paths.env_file())
            config = Config.load()
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn(("input", "Keep them in [1]: "), prompts)
        self.assertEqual(values["OPTICNERVE_SECRET_STORE"], "keyring")
        self.assertNotIn("OPTICNERVE_CAMERA_PASSWORD", values)
        self.assertNotIn("OPTICNERVE_CLOUD_PASSWORD", values)
        self.assertEqual(keyring.names(), ["OPTICNERVE_CAMERA_PASSWORD", "OPTICNERVE_CLOUD_PASSWORD"])
        self.assertEqual((config.camera_password, config.tapo_cloud_password), (CAMERA_SECRET, CLOUD_SECRET))
        for secret in (CAMERA_SECRET, CLOUD_SECRET):
            self.assertNotIn(secret, stdout + stderr)

    def test_a_rerun_keeps_the_store_and_the_passwords_in_the_keyring(self):
        keyring = FakeKeyring()
        with temp_home(keyring=keyring):
            paths.env_file().write_text(
                "OPTICNERVE_HOST=192.0.2.10\nOPTICNERVE_CAMERA_USER=old\nOPTICNERVE_SECRET_STORE=keyring\n", encoding="utf-8"
            )
            secret_store.save("OPTICNERVE_CAMERA_PASSWORD", CAMERA_SECRET, "keyring")
            secret_store.save("OPTICNERVE_CLOUD_PASSWORD", "cloud-old", "keyring")
            (exit_code, _stdout, stderr), prompts = self.run_wizard(answers=["1", "", "", "", "", "", ""], secrets=["", ""])
            values = read_env_file(paths.env_file())
            config = Config.load()
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn(("input", "Keep them in [1]: "), prompts)
        self.assertEqual(" ".join(prompt for _kind, prompt in prompts).count("Enter keeps the current one"), 2)
        self.assertEqual((values["OPTICNERVE_CAMERA_USER"], values["OPTICNERVE_SECRET_STORE"]), ("old", "keyring"))
        self.assertEqual((config.camera_password, config.tapo_cloud_password), (CAMERA_SECRET, "cloud-old"))

    def test_choosing_a_keyring_that_does_not_answer_asks_again(self):
        with temp_home():
            (exit_code, stdout, stderr), _prompts = self.run_wizard(
                answers=["1", "u", "keyring", "2", "", "", "", ""], secrets=[CAMERA_SECRET, ""]
            )
            values = read_env_file(paths.env_file())
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn("No operating-system keyring answers", stdout)
        self.assertEqual(values["OPTICNERVE_SECRET_STORE"], "file")


if __name__ == "__main__":
    unittest.main()
