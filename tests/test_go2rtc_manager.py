import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import unittest
import warnings
import zipfile
from pathlib import Path
from typing import Iterator, List
from unittest.mock import MagicMock, patch

from opticnerve import go2rtc_manager as manager
from opticnerve.cli import build_parser, main
from opticnerve.commands import go2rtc as go2rtc_commands
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.speaker import go2rtc_api_password

from .helpers import CAMERA_ENV, temp_home

# The base interpreter, so the pid we track is the process itself and not a venv launcher stub.
PYTHON = getattr(sys, "_base_executable", sys.executable)
SLEEPER = "import sys, time\nprint('fake go2rtc', ' '.join(sys.argv[1:]), flush=True)\ntime.sleep(30)\n"
CRASHER = (
    "import sys\n"
    "print('connecting rtsp://camera-user:camera-pass@192.0.2.10:554/stream1', flush=True)\n"
    "print('fatal: cannot bind', file=sys.stderr, flush=True)\n"
    "sys.exit(3)\n"
)
ENV_REPORTER = (
    "import json, os, time\n"
    "names = ['OPTICNERVE_RELAY_CAMERA_PASSWORD_1', 'OPTICNERVE_RELAY_API_PASSWORD', 'OPTICNERVE_CAMERA_PASSWORD',\n"
    "         'OPTICNERVE_CLOUD_PASSWORD', 'OPENAI_API_KEY', 'OPTICNERVE_MIND_API_KEY', 'PATH']\n"
    "print(json.dumps({name: os.environ.get(name) for name in names}), flush=True)\n"
    "time.sleep(30)\n"
)


def fake_response(chunks: List[bytes], status_code: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.iter_content.return_value = iter(chunks)
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


def zip_bytes(members: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


@contextlib.contextmanager
def fake_binary(home: Path, script: str) -> Iterator[Path]:
    """Run a small Python script instead of the real go2rtc binary."""
    script_path = home / "fake_go2rtc.py"
    script_path.write_text(script, encoding="utf-8")

    def command(config, config_path):
        return [PYTHON, "-I", str(script_path), "-c", str(config_path)]

    with patch.object(manager, "launch_command", side_effect=command):
        yield script_path


def quiet_start(*args, **kwargs):
    # start() drops its Popen handle while the child keeps running, by design.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        return manager.start(*args, **kwargs)


class PlatformAssetTests(unittest.TestCase):
    def test_platform_mapping(self):
        cases = [
            ("Windows", "AMD64", "go2rtc_win64.zip"),
            ("Windows", "ARM64", "go2rtc_win_arm64.zip"),
            ("Darwin", "arm64", "go2rtc_mac_arm64.zip"),
            ("Darwin", "x86_64", "go2rtc_mac_amd64.zip"),
            ("Linux", "x86_64", "go2rtc_linux_amd64"),
            ("Linux", "aarch64", "go2rtc_linux_arm64"),
            ("Linux", "arm64", "go2rtc_linux_arm64"),
            ("Linux", "armv7l", "go2rtc_linux_arm"),
            ("Linux", "armv6l", "go2rtc_linux_armv6"),
            ("Linux", "i386", "go2rtc_linux_i386"),
            ("Linux", "i686", "go2rtc_linux_i386"),
        ]
        for system, machine, asset in cases:
            with self.subTest(system=system, machine=machine):
                self.assertEqual(manager.platform_asset(system, machine), asset)

    def test_every_mapped_asset_has_a_pinned_digest(self):
        for asset in set(manager.PLATFORM_ASSETS.values()):
            with self.subTest(asset=asset):
                self.assertRegex(manager.ASSET_SHA256[asset], r"^[0-9a-f]{64}$")

    def test_unsupported_platform_points_to_releases(self):
        with self.assertRaises(ConfigError) as caught:
            manager.platform_asset("Linux", "mips")
        self.assertIn(manager.RELEASES_URL, str(caught.exception))
        self.assertIn("OPTICNERVE_GO2RTC_BIN", str(caught.exception))

    def test_download_url_is_pinned(self):
        self.assertEqual(
            manager.asset_url("go2rtc_win64.zip"),
            "https://github.com/AlexxIT/go2rtc/releases/download/v1.9.15/go2rtc_win64.zip",
        )

    def test_version_check(self):
        self.assertTrue(manager.is_pinned_version("go2rtc version 1.9.15 windows/amd64"))
        self.assertFalse(manager.is_pinned_version("go2rtc version 1.9.14 windows/amd64"))
        self.assertFalse(manager.is_pinned_version("go2rtc version 1.9.150"))


class DownloadTests(unittest.TestCase):
    def test_matching_digest_keeps_the_file(self):
        payload = [b"fake-", b"go2rtc"]
        digest = hashlib.sha256(b"".join(payload)).hexdigest()
        with temp_home() as home, patch.dict(manager.ASSET_SHA256, {"go2rtc_linux_amd64": digest}):
            dest = home / "asset.download"
            with patch.object(manager.requests, "get", return_value=fake_response(payload)) as get:
                self.assertEqual(manager.download_asset("go2rtc_linux_amd64", dest), digest)
            self.assertEqual(dest.read_bytes(), b"fake-go2rtc")
            self.assertTrue(get.call_args.kwargs["stream"])
            self.assertIsNotNone(get.call_args.kwargs["timeout"])
            self.assertIn("/v1.9.15/go2rtc_linux_amd64", get.call_args.args[0])

    def test_mismatching_digest_deletes_the_file(self):
        with temp_home() as home:
            dest = home / "asset.download"
            with patch.object(manager.requests, "get", return_value=fake_response([b"tampered"])):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch for go2rtc_win64.zip"):
                    manager.download_asset("go2rtc_win64.zip", dest)
            self.assertFalse(dest.exists())

    def test_http_error_fails(self):
        with temp_home() as home:
            dest = home / "asset.download"
            with patch.object(manager.requests, "get", return_value=fake_response([], status_code=404)):
                with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
                    manager.download_asset("go2rtc_win64.zip", dest)
            self.assertFalse(dest.exists())


class ExtractTests(unittest.TestCase):
    def extract(self, home: Path, members: dict) -> Path:
        archive = home / "bundle.zip"
        archive.write_bytes(zip_bytes(members))
        dest = home / "go2rtc.staging"
        manager.extract_binary(archive, dest)
        return dest

    def test_picks_the_binary_member(self):
        with temp_home() as home:
            dest = self.extract(home, {"README.md": b"docs", "go2rtc.exe": b"binary", "LICENSE": b"mit"})
            self.assertEqual(dest.read_bytes(), b"binary")

    def test_accepts_a_binary_inside_a_folder(self):
        with temp_home() as home:
            dest = self.extract(home, {"go2rtc_mac_arm64/go2rtc": b"mac-binary"})
            self.assertEqual(dest.read_bytes(), b"mac-binary")

    def test_missing_or_ambiguous_binary_fails(self):
        with temp_home() as home:
            with self.assertRaisesRegex(RuntimeError, "found: none"):
                self.extract(home, {"README.md": b"docs"})
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                self.extract(home, {"a/go2rtc": b"1", "b/go2rtc": b"2"})


class BinaryPathTests(unittest.TestCase):
    def test_missing_install_says_how_to_install(self):
        with temp_home():
            with self.assertRaisesRegex(ConfigError, "Run: opticnerve go2rtc install"):
                manager.binary_path(Config.load())

    def test_custom_binary_is_relative_to_home(self):
        with temp_home({"OPTICNERVE_GO2RTC_BIN": "tools/go2rtc-custom"}) as home:
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_GO2RTC_BIN does not exist"):
                manager.binary_path(Config.load())
            (home / "tools").mkdir()
            (home / "tools" / "go2rtc-custom").write_bytes(b"binary")
            self.assertEqual(manager.binary_path(Config.load()), home / "tools" / "go2rtc-custom")

    def test_installed_binary_lives_in_home_bin(self):
        with temp_home() as home:
            expected = "go2rtc.exe" if os.name == "nt" else "go2rtc"
            self.assertEqual(manager.installed_binary_path(), home / "bin" / expected)


class InstallTests(unittest.TestCase):
    ZIP = zip_bytes({"go2rtc.exe": b"new-binary", "README.md": b"docs"})

    def run_install(self, version_output: str, force: bool = False):
        digest = hashlib.sha256(self.ZIP).hexdigest()
        with (
            patch.dict(manager.ASSET_SHA256, {"go2rtc_win64.zip": digest}),
            patch.object(manager, "platform_asset", return_value="go2rtc_win64.zip"),
            patch.object(manager.requests, "get", return_value=fake_response([self.ZIP])) as get,
            patch.object(manager, "binary_version", return_value=version_output),
        ):
            return manager.install(Config.load(), force), get

    def test_refuses_when_a_custom_binary_is_configured(self):
        with temp_home({"OPTICNERVE_GO2RTC_BIN": "/opt/go2rtc"}):
            with patch.object(manager.requests, "get") as get:
                with self.assertRaisesRegex(ConfigError, "OPTICNERVE_GO2RTC_BIN is set"):
                    manager.install(Config.load())
            get.assert_not_called()

    def test_installs_verified_binary_and_cleans_up(self):
        with temp_home() as home:
            result, _ = self.run_install("go2rtc version 1.9.15 windows/amd64")
            target = manager.installed_binary_path()
            self.assertTrue(result["installed"])
            self.assertEqual(target.read_bytes(), b"new-binary")
            self.assertEqual(sorted(path.name for path in (home / "bin").iterdir()), [target.name])
            self.assertEqual(list((home / "runtime").iterdir()), [])
            self.assertEqual(result["sha256"], hashlib.sha256(self.ZIP).hexdigest())

    def test_wrong_version_is_not_installed(self):
        with temp_home() as home:
            with self.assertRaisesRegex(RuntimeError, "expected version 1.9.15"):
                self.run_install("go2rtc version 1.9.14 windows/amd64")
            self.assertEqual(list((home / "bin").iterdir()), [])
            self.assertEqual(list((home / "runtime").iterdir()), [])

    def test_already_installed_skips_download(self):
        with temp_home():
            target = manager.installed_binary_path()
            target.parent.mkdir(parents=True)
            target.write_bytes(b"old-binary")
            result, get = self.run_install("go2rtc version 1.9.15 windows/amd64")
            self.assertFalse(result["installed"])
            self.assertEqual(result["version"], "go2rtc version 1.9.15 windows/amd64")
            get.assert_not_called()
            self.assertEqual(target.read_bytes(), b"old-binary")
            result, get = self.run_install("go2rtc version 1.9.15 windows/amd64", force=True)
            self.assertTrue(result["installed"])
            self.assertEqual(target.read_bytes(), b"new-binary")

    def test_refuses_while_go2rtc_runs(self):
        with temp_home():
            with patch.object(manager, "running_record", return_value=manager.PidRecord(1234, "x")):
                with self.assertRaisesRegex(RuntimeError, "Stop it first"):
                    self.run_install("go2rtc version 1.9.15 windows/amd64")


class ProcessMarkerTests(unittest.TestCase):
    def test_own_process_has_a_stable_marker(self):
        marker = manager.process_start_marker(os.getpid())
        self.assertIsNotNone(marker)
        self.assertEqual(manager.process_start_marker(os.getpid()), marker)

    def test_finished_process_has_no_marker(self):
        process = subprocess.Popen([PYTHON, "-I", "-c", "pass"])
        process.wait(timeout=30)
        self.assertIsNone(manager.process_start_marker(process.pid))

    def test_linux_marker_is_the_start_time_field(self):
        fields_3_to_21 = "S " + " ".join(["0"] * 18)
        stat = f"1234 (go 2rtc (x)) {fields_3_to_21} 987654 1 2 3\n"
        with patch.object(manager.Path, "read_text", return_value=stat):
            self.assertEqual(manager._linux_start_marker(1234), "987654")
        with patch.object(manager.Path, "read_text", return_value=stat.replace(") S ", ") Z ")):
            self.assertIsNone(manager._linux_start_marker(1234))

    def test_ps_marker_skips_zombies_and_missing_processes(self):
        def run(stdout: str, code: int = 0):
            return patch.object(
                manager.subprocess, "run", return_value=subprocess.CompletedProcess([], code, stdout=stdout, stderr="")
            )

        with run("Ss   Sun Oct 25 12:30:52 2026\n"):
            self.assertEqual(manager._ps_start_marker(1234), "Sun Oct 25 12:30:52 2026")
        with run("Z+   Sun Oct 25 12:30:52 2026\n"):
            self.assertIsNone(manager._ps_start_marker(1234))
        with run("", code=1):
            self.assertIsNone(manager._ps_start_marker(1234))

    def test_unreadable_pid_file_fails(self):
        with temp_home():
            manager.pid_file().write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Unreadable go2rtc pid file"):
                manager.read_pid_record()


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.home_context = temp_home(CAMERA_ENV)
        self.home = self.home_context.__enter__()
        self.addCleanup(self.home_context.__exit__, None, None, None)
        self.addCleanup(self.kill_leftover)

    def kill_leftover(self):
        record = manager.read_pid_record() if manager.pid_file().is_file() else None
        if record is not None and manager.is_same_process(record):
            manager._terminate(record)

    def test_go2rtc_gets_what_its_config_refers_to_and_none_of_the_secrets_the_bridge_loaded(self):
        loaded = {
            "OPENAI_API_KEY": "sk-test-key",
            "OPTICNERVE_CLOUD_PASSWORD": "cloud-pass",
            "OPTICNERVE_MIND_API_KEY": "mind-key",
        }
        with patch.dict(os.environ, loaded):
            config = Config.load()
            with fake_binary(self.home, ENV_REPORTER), patch.object(manager, "api_answers", side_effect=[False, False, True]):
                quiet_start(config, "rtsp")
        deadline = time.monotonic() + 10
        while not manager.log_file().read_text(encoding="utf-8").strip() and time.monotonic() < deadline:
            time.sleep(0.05)
        seen = json.loads(manager.log_file().read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(seen["OPTICNERVE_RELAY_CAMERA_PASSWORD_1"], "camera-pass")
        self.assertEqual(seen["OPTICNERVE_RELAY_API_PASSWORD"], go2rtc_api_password())
        self.assertTrue(seen["PATH"])
        for name in ("OPTICNERVE_CAMERA_PASSWORD", *loaded):
            self.assertIsNone(seen[name], name)

    def test_the_child_environment_drops_a_hand_written_tapo_source_too(self):
        with patch.dict(
            os.environ, {"OPTICNERVE_GO2RTC_TAPO_URL": "tapo://admin:ABCDEF@192.0.2.10", "OPTICNERVE_HOST": "192.0.2.10"}
        ):
            environment = manager.child_environment({"OPTICNERVE_RELAY_TAPO_URL": "tapo://admin:ABCDEF@192.0.2.10"})
        self.assertNotIn("OPTICNERVE_GO2RTC_TAPO_URL", set(environment))
        self.assertNotIn("OPTICNERVE_CAMERA_PASSWORD", set(environment))
        self.assertEqual(environment["OPTICNERVE_HOST"], "192.0.2.10")
        self.assertEqual(environment["OPTICNERVE_RELAY_TAPO_URL"], "tapo://admin:ABCDEF@192.0.2.10")

    def test_start_status_stop(self):
        config = Config.load()
        with fake_binary(self.home, SLEEPER), patch.object(manager, "api_answers", side_effect=[False, False, True]):
            result = quiet_start(config, "rtsp")
        self.assertTrue(result["started"])
        record = manager.read_pid_record()
        self.assertEqual(record.pid, result["pid"])
        self.assertTrue(manager.is_same_process(record))
        self.assertIn("127.0.0.1:1984", Path(result["config"]).read_text(encoding="utf-8"))

        with patch.object(manager, "api_answers", return_value=False):
            report = manager.status(config)
        self.assertTrue(report["running"])
        self.assertEqual(report["pid"], record.pid)
        self.assertFalse(report["api"])
        self.assertIsNone(report["binary"])
        self.assertIn("go2rtc install", report["binary_error"])

        with fake_binary(self.home, SLEEPER), patch.object(manager, "api_answers", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                quiet_start(config, "rtsp")

        stopped = manager.stop(config)
        self.assertTrue(stopped["stopped"])
        self.assertFalse(manager.pid_file().exists())
        self.assertFalse(manager.is_same_process(record))
        self.assertIn("fake go2rtc -c", manager.logs(config, 5))
        self.assertFalse(manager.stop(config)["stopped"])

    def test_refuses_when_the_api_already_answers(self):
        with fake_binary(self.home, SLEEPER), patch.object(manager, "api_answers", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "already answers"):
                quiet_start(Config.load(), "rtsp")
            manager.launch_command.assert_called_once()
        self.assertFalse(manager.pid_file().exists())
        self.assertFalse(manager.log_file().exists())

    def test_crash_during_startup_reports_masked_log(self):
        with fake_binary(self.home, CRASHER), patch.object(manager, "api_answers", return_value=False):
            with self.assertRaises(RuntimeError) as caught:
                quiet_start(Config.load(), "rtsp")
        message = str(caught.exception)
        self.assertIn("exited with code 3", message)
        self.assertIn("rtsp://***@192.0.2.10", message)
        self.assertIn("fatal: cannot bind", message)
        self.assertNotIn("camera-pass", message)
        self.assertFalse(manager.pid_file().exists())

    def test_timeout_stops_the_process(self):
        with fake_binary(self.home, SLEEPER), patch.object(manager, "api_answers", return_value=False):
            with patch.object(manager, "_stop_child", wraps=manager._stop_child) as stop_child:
                with self.assertRaisesRegex(RuntimeError, "did not answer"):
                    quiet_start(Config.load(), "rtsp", wait_seconds=0.5)
        process = stop_child.call_args.args[0]
        self.assertIsNotNone(process.poll())
        self.assertFalse(manager.pid_file().exists())

    def test_stale_pid_file_is_removed_without_killing(self):
        process = subprocess.Popen([PYTHON, "-I", "-c", "import time; time.sleep(30)"])
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        manager.write_pid_record(manager.PidRecord(process.pid, "not-its-start-time"))
        result = manager.stop(Config.load())
        self.assertFalse(result["stopped"])
        self.assertIn("stale", result["message"])
        self.assertFalse(manager.pid_file().exists())
        time.sleep(0.2)
        self.assertIsNone(process.poll())

    def test_start_replaces_a_stale_pid_file(self):
        manager.write_pid_record(manager.PidRecord(os.getpid(), "not-its-start-time"))
        with fake_binary(self.home, SLEEPER), patch.object(manager, "api_answers", side_effect=[False, True]):
            result = quiet_start(Config.load(), "rtsp")
        self.assertNotEqual(manager.read_pid_record().pid, os.getpid())
        self.assertEqual(manager.stop(Config.load())["pid"], result["pid"])

    def test_start_requires_the_generated_api_address(self):
        for url in ("http://127.0.0.1:1985", "http://192.0.2.20:1984"):
            with self.subTest(url=url), temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_URL": url}):
                with fake_binary(self.home, SLEEPER):
                    with self.assertRaisesRegex(ConfigError, "OPTICNERVE_GO2RTC_URL"):
                        quiet_start(Config.load(), "rtsp")

    def test_missing_camera_config_fails_before_probing(self):
        with temp_home(), fake_binary(self.home, SLEEPER), patch.object(manager, "api_answers") as probe:
            with self.assertRaisesRegex(ConfigError, "No camera to serve"):
                quiet_start(Config.load(), "rtsp")
        probe.assert_not_called()

    def test_status_lists_masked_streams(self):
        streams = {
            "tapo_cam": {"producers": [{"url": "rtsp://camera-user:camera-pass@192.0.2.10:554/stream1"}], "consumers": None},
            "tapo_cam_sub": {"producers": None},
        }
        with (
            patch.object(manager, "api_answers", return_value=True),
            patch.object(manager, "go2rtc_status", return_value=streams),
        ):
            report = manager.status(Config.load())
        self.assertEqual(report["streams"], {"tapo_cam": ["rtsp://***@192.0.2.10:554/stream1"], "tapo_cam_sub": []})
        self.assertFalse(report["running"])


class LogTests(unittest.TestCase):
    def test_tail_is_masked_and_limited(self):
        with temp_home():
            lines = [f"line {index}" for index in range(10)] + ["source tapo://cloud%40pass@192.0.2.10"]
            manager.log_file().write_text("\n".join(lines) + "\n", encoding="utf-8")
            text = manager.logs(Config.load(), 3)
            self.assertEqual(text.splitlines(), ["line 8", "line 9", "source tapo://***@192.0.2.10"])

    def test_missing_log_and_bad_line_count_fail(self):
        with temp_home():
            with self.assertRaisesRegex(RuntimeError, "No go2rtc log"):
                manager.logs(Config.load(), 5)
            with self.assertRaisesRegex(ConfigError, "greater than 0"):
                manager.logs(Config.load(), 0)


class CliTests(unittest.TestCase):
    def test_subcommands_parse(self):
        parser = build_parser()
        args = parser.parse_args(["go2rtc", "start", "--mode", "tapo", "--tapo-auth", "md5"])
        self.assertIs(args.handler, go2rtc_commands.cmd_start)
        self.assertEqual((args.mode, args.tapo_auth), ("tapo", "md5"))
        self.assertTrue(parser.parse_args(["go2rtc", "install", "--force"]).force)
        self.assertEqual(parser.parse_args(["go2rtc", "logs", "--lines", "7"]).lines, 7)
        self.assertIs(parser.parse_args(["go2rtc", "config"]).handler, go2rtc_commands.cmd_config)

    def test_old_commands_are_gone(self):
        parser = build_parser()
        for argv in (["go2rtc-config"], ["go2rtc-status"], ["go2rtc"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(argv)

    def test_install_with_custom_binary_exits_with_config_error(self):
        with temp_home({"OPTICNERVE_GO2RTC_BIN": "/opt/go2rtc"}):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(main(["go2rtc", "install"]), 2)
            self.assertIn("OPTICNERVE_GO2RTC_BIN is set", stderr.getvalue())

    def test_config_prints_the_yaml_path_and_the_variables_it_refers_to(self):
        with temp_home(CAMERA_ENV) as home:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(main(["go2rtc", "config", "--mode", "rtsp"]), 0)
            printed = json.loads(stdout.getvalue())
            self.assertEqual(Path(printed["config"]), home / "runtime" / "go2rtc.yaml")
            self.assertEqual(printed["environment"], ["OPTICNERVE_RELAY_API_PASSWORD", "OPTICNERVE_RELAY_CAMERA_PASSWORD_1"])
            self.assertNotIn("camera-pass", stdout.getvalue())

    def test_stop_without_pid_file_prints_json(self):
        with temp_home():
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(main(["go2rtc", "stop"]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["stopped"], False)
            self.assertTrue(re.search("not running", stdout.getvalue()))


if __name__ == "__main__":
    unittest.main()
