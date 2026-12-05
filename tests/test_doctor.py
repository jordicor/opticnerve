import contextlib
import io
import json
import os
import sys
import types
import unittest
from typing import Dict, List
from unittest.mock import MagicMock, patch

import requests

from opticnerve import doctor, paths, proc
from opticnerve.cli import main
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.personas import list_personas, load_persona

from .helpers import CAMERA_ENV, temp_home


def persona_sound_names() -> tuple:
    names = set()
    for item in list_personas():
        names.update(emotion.sound for emotion in load_persona(item["name"]).emotions.values())
    return tuple(sorted(names))


@contextlib.contextmanager
def fake_tools(sound_names=None):
    """ffmpeg/ffprobe on PATH and the sounds interface, so results do not depend on this machine."""
    module = types.ModuleType("opticnerve.sounds")
    with temp_home():
        module.SOUND_NAMES = sound_names if sound_names is not None else persona_sound_names()
    with patch.dict(sys.modules, {"opticnerve.sounds": module}):
        with patch("opticnerve.doctor.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            yield


def by_id(checks: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {item["id"]: item for item in checks}


def run_offline() -> Dict[str, Dict[str, str]]:
    return by_id(doctor.run_doctor(Config.load)["checks"])


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = body
        self.text = text or (json.dumps(body) if body is not None else "")

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


class OfflineCheckTests(unittest.TestCase):
    def test_missing_camera_fails_with_setup_fix(self):
        with fake_tools(), temp_home():
            checks = run_offline()
            home = paths.home()
        self.assertEqual(checks["camera"]["status"], "fail")
        self.assertIn("OPTICNERVE_HOST", checks["camera"]["message"])
        self.assertEqual(checks["camera"]["fix"], "opticnerve setup")
        self.assertEqual(checks["home"]["status"], "warn")
        self.assertIn(str(home), checks["home"]["message"])

    def test_complete_config_has_no_failures(self):
        with fake_tools(), temp_home(CAMERA_ENV) as home:
            (home / ".env").write_text("OPTICNERVE_PET_NAME=Bolita\n", encoding="utf-8")
            report = doctor.run_doctor(Config.load)
        checks = by_id(report["checks"])
        self.assertEqual(report["summary"]["fail"], 0, [item for item in report["checks"] if item["status"] == "fail"])
        for check_id in ("python", "ffmpeg", "ffprobe", "home", "config", "camera", "persona", "gestures", "speech"):
            self.assertEqual(checks[check_id]["status"], "ok", checks[check_id])
        self.assertIn("192.0.2.10", checks["camera"]["message"])
        self.assertIn("Bolita", checks["persona"]["message"])
        self.assertEqual(checks["go2rtc-bin"]["status"], "warn")
        self.assertEqual(checks["go2rtc-bin"]["fix"], "opticnerve go2rtc install")
        self.assertEqual(checks["speaker"]["status"], "warn")
        self.assertFalse(any(check_id.startswith(("rtsp", "onvif-port", "go2rtc-api")) for check_id in checks))

    def test_voice_mode_without_key_fails(self):
        with fake_tools(), temp_home({**CAMERA_ENV, "OPTICNERVE_SPEECH": "voice"}):
            checks = run_offline()
        self.assertEqual(checks["speech"]["status"], "fail")
        self.assertIn("ELEVENLABS_API_KEY", checks["speech"]["message"])
        self.assertIn("OPTICNERVE_SPEECH=babble", checks["speech"]["fix"])

    def test_voice_mode_with_malformed_voice_id_fails(self):
        env = {
            **CAMERA_ENV,
            "OPTICNERVE_SPEECH": "voice",
            "ELEVENLABS_API_KEY": "key-1234",
            "ELEVENLABS_VOICE_ID": "conversation",
        }
        with fake_tools(), temp_home(env):
            checks = run_offline()
        self.assertEqual(checks["speech"]["status"], "fail")
        self.assertIn("20-character", checks["speech"]["message"])

    def test_voice_mode_with_key_and_voice_is_ok(self):
        env = {**CAMERA_ENV, "OPTICNERVE_SPEECH": "voice", "ELEVENLABS_API_KEY": "key-1234", "ELEVENLABS_VOICE_ID": "A" * 20}
        with fake_tools(), temp_home(env):
            checks = run_offline()
        self.assertEqual(checks["speech"]["status"], "ok")

    def test_config_error_is_reported_and_dependent_checks_skip(self):
        with fake_tools(), temp_home({"OPTICNERVE_LANGUAGE": "fr"}):
            checks = run_offline()
        self.assertEqual(checks["config"]["status"], "fail")
        self.assertIn("OPTICNERVE_LANGUAGE", checks["config"]["message"])
        for check_id in ("camera", "persona", "speech", "speaker", "stt"):
            self.assertEqual(checks[check_id]["status"], "skip")
        self.assertEqual(checks["gestures"]["status"], "ok")

    def test_persona_with_unknown_sound_and_gesture_fails(self):
        with fake_tools(sound_names=("happy",)), temp_home(CAMERA_ENV) as home:
            folder = home / "personas" / "kawaii"
            folder.mkdir(parents=True)
            (folder / "persona.json").write_text(
                json.dumps({"emotions": {"joy": {"gesture": "moonwalk", "sound": "kazoo"}}}), encoding="utf-8"
            )
            (folder / "prompt.en.md").write_text("You are {name}.", encoding="utf-8")
            (folder / "phrases.en.json").write_text(json.dumps({"hi": "Hi!"}), encoding="utf-8")
            checks = run_offline()
        self.assertEqual(checks["persona"]["status"], "fail")
        self.assertIn("unknown sound 'kazoo'", checks["persona"]["message"])
        self.assertIn("unknown gesture 'moonwalk'", checks["persona"]["message"])

    def test_persona_without_the_language_fails(self):
        with fake_tools(), temp_home({**CAMERA_ENV, "OPTICNERVE_LANGUAGE": "es"}) as home:
            folder = home / "personas" / "kawaii"
            folder.mkdir(parents=True)
            (folder / "persona.json").write_text(
                json.dumps({"emotions": {"happy": {"gesture": "yes", "sound": "happy"}}}), encoding="utf-8"
            )
            (folder / "prompt.en.md").write_text("You are {name}.", encoding="utf-8")
            checks = run_offline()
        self.assertEqual(checks["persona"]["status"], "fail")
        self.assertIn("OPTICNERVE_LANGUAGE to one of: en", checks["persona"]["fix"])

    def test_invalid_host_and_cloud_stt_without_key_fail(self):
        env = {**CAMERA_ENV, "OPTICNERVE_HOST": "rtsp://192.0.2.10", "OPTICNERVE_STT_BACKEND": "openai"}
        with fake_tools(), temp_home(env):
            checks = run_offline()
        self.assertEqual(checks["camera"]["status"], "fail")
        self.assertIn("bare IP", checks["camera"]["message"])
        self.assertEqual(checks["stt"]["status"], "fail")
        self.assertIn("OPENAI_API_KEY", checks["stt"]["message"])

    def test_speaker_with_cloud_password_is_ok_and_bad_auth_fails(self):
        with fake_tools(), temp_home({**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": "cloud-pass"}):
            self.assertEqual(run_offline()["speaker"]["status"], "ok")
        env = {**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": "cloud-pass", "OPTICNERVE_GO2RTC_TAPO_AUTH": "account"}
        with fake_tools(), temp_home(env):
            speaker = run_offline()["speaker"]
        self.assertEqual(speaker["status"], "fail")
        self.assertIn("OPTICNERVE_CLOUD_USER", speaker["message"])

    def test_missing_ffmpeg_gets_an_os_specific_install_command(self):
        with fake_tools(), temp_home(CAMERA_ENV):
            with patch("opticnerve.doctor.shutil.which", return_value=None):
                checks = run_offline()
        self.assertEqual(checks["ffmpeg"]["status"], "fail")
        self.assertEqual(checks["ffmpeg"]["fix"], doctor.ffmpeg_install_command())
        self.assertIn("winget", doctor.ffmpeg_install_command("win32"))
        self.assertIn("brew", doctor.ffmpeg_install_command("darwin"))
        self.assertIn("apt", doctor.ffmpeg_install_command("linux"))

    def test_a_chocolatey_shim_of_ffmpeg_is_refused_with_the_way_to_the_real_one(self):
        shim = r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"
        with patch.object(proc.sys, "platform", "win32"), patch.dict(os.environ):
            os.environ.pop("ChocolateyInstall", None)
            with patch.object(proc.shutil, "which", return_value=shim):
                item = doctor.check_executable("ffmpeg")
                with self.assertRaisesRegex(ConfigError, r"Chocolatey shim .*winget install"):
                    proc.require_real_executable("ffmpeg")
            self.assertEqual(item["status"], "fail")
            self.assertIn(r"C:\ProgramData\chocolatey\lib\ffmpeg", item["fix"])
            os.environ["ChocolateyInstall"] = r"D:\Tools\Choco"
            with patch.object(proc.shutil, "which", return_value=r"d:\tools\choco\BIN\ffmpeg.exe"):
                self.assertEqual(doctor.check_executable("ffmpeg")["status"], "fail", "a custom Chocolatey folder too")
            with patch.object(proc.shutil, "which", return_value=r"C:\ffmpeg\bin\ffmpeg.exe"):
                self.assertEqual(doctor.check_executable("ffmpeg")["status"], "ok")
                proc.require_real_executable("ffmpeg")
        with patch.object(proc.shutil, "which", return_value=shim), patch.object(proc.sys, "platform", "linux"):
            self.assertIsNone(proc.chocolatey_shim("ffmpeg"), "only Windows has Chocolatey shims")

    def test_old_python_fails(self):
        self.assertEqual(doctor.check_python((3, 10, 4))["status"], "fail")
        self.assertEqual(doctor.check_python((3, 11, 0))["status"], "ok")

    def test_go2rtc_binary_checks(self):
        with temp_home(CAMERA_ENV):
            binary = doctor.managed_go2rtc_binary()
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"\xcf\xfa\xed\xfe")
            not_runnable = OSError("[WinError 193] %1 is not a valid Win32 application")
            with patch("opticnerve.doctor.subprocess.run", side_effect=not_runnable):
                broken = doctor.check_go2rtc_binary(Config.load())
            completed = MagicMock(returncode=0, stdout="go2rtc version 1.9.14 windows/amd64\n", stderr="")
            with patch("opticnerve.doctor.subprocess.run", return_value=completed):
                working = doctor.check_go2rtc_binary(Config.load())
            self.assertEqual(binary.parent, paths.home() / "bin")
        self.assertEqual(broken["status"], "fail")
        self.assertIn("wrong OS or CPU", broken["message"])
        self.assertEqual(broken["fix"], "opticnerve go2rtc install")
        self.assertEqual(working["status"], "ok")
        self.assertIn("1.9.14", working["message"])
        with temp_home({**CAMERA_ENV, "OPTICNERVE_GO2RTC_BIN": "tools/go2rtc"}):
            custom = doctor.check_go2rtc_binary(Config.load())
        self.assertEqual(custom["status"], "fail")
        self.assertIn("OPTICNERVE_GO2RTC_BIN", custom["message"])

    def test_wake_engine_without_its_package_fails(self):
        with fake_tools(), temp_home({**CAMERA_ENV, "OPTICNERVE_WAKE_ENGINE": "porcupine"}):
            with patch("opticnerve.doctor.importlib.util.find_spec", return_value=None):
                checks = run_offline()
        self.assertEqual(checks["extra-wake"]["status"], "fail")
        # --inexact: a plain uv sync would uninstall the extras that are already there.
        self.assertEqual(checks["extra-wake"]["fix"], "uv sync --inexact --extra wake")
        self.assertEqual(checks["extra-vision"]["status"], "warn")
        self.assertEqual(checks["extra-vision"]["fix"], "uv sync --inexact --extra vision")
        self.assertEqual(checks["onvif-lib"]["status"], "fail")
        self.assertEqual(checks["onvif-lib"]["fix"], "uv sync --inexact")

    @unittest.skipUnless(os.name == "posix", "file modes are POSIX-only")
    def test_a_bridge_home_other_users_can_read_warns(self):
        with fake_tools(), temp_home(CAMERA_ENV) as home:
            env = home / ".env"
            env.write_text("", encoding="utf-8")
            env.chmod(0o600)
            home.chmod(0o700)
            self.assertEqual(run_offline()["home"]["status"], "ok")
            for path, mode in ((env, 0o644), (home, 0o755)):
                with self.subTest(path=path.name):
                    path.chmod(mode)
                    checks = run_offline()
                    self.assertEqual(checks["home"]["status"], "warn")
                    self.assertEqual(checks["home"]["fix"], f"chmod -R go-rwx {home}")
                    path.chmod(0o700 if path is home else 0o600)


class LiveCheckTests(unittest.TestCase):
    def fake_get(self, url, headers=None, auth=None, timeout=None):
        if url.endswith("/api") or url.endswith("/api/streams"):
            raise requests.ConnectionError("HTTPConnectionPool(host='127.0.0.1', port=1984): refused")
        if url.endswith("/v1/user"):
            self.assertEqual(headers, {"xi-api-key": "eleven-key"})
            return FakeResponse(401, {"detail": {"status": "invalid_api_key"}})
        if url.endswith("/api/tags"):
            return FakeResponse(200, {"models": [{"name": "llama3.2:latest"}]})
        if url.endswith("/health"):
            return FakeResponse(200, {"status": "ok", "model": "large-v3"})
        raise AssertionError(f"unexpected URL {url}")

    def fake_connect(self, address, timeout=None):
        if address[1] == 2020:
            raise OSError("timed out")
        return contextlib.nullcontext()

    def test_live_checks_report_each_failure_masked(self):
        env = {
            **CAMERA_ENV,
            "ELEVENLABS_API_KEY": "eleven-key",
            "OPTICNERVE_OLLAMA_MODEL": "qwen3:8b",
            "OPTICNERVE_STT_URL": "http://192.0.2.20:8000/v1/audio/transcriptions",
        }
        rtsp_error = RuntimeError(
            "Command failed with exit code 1: rtsp://camera-user:camera-pass@192.0.2.10:554/stream1: "
            "401 Unauthorized (camera-pass)"
        )
        with fake_tools(), temp_home(env):
            with (
                patch("opticnerve.doctor.socket.create_connection", side_effect=self.fake_connect),
                patch("opticnerve.doctor.probe", side_effect=rtsp_error),
                patch("opticnerve.doctor.get_onvif_services") as onvif,
                patch("opticnerve.doctor.requests.get", side_effect=self.fake_get),
            ):
                report = doctor.run_doctor(Config.load, live=True)
        onvif.assert_not_called()
        checks = by_id(report["checks"])
        self.assertEqual(checks["rtsp-port"]["status"], "ok")
        self.assertEqual(checks["onvif-port"]["status"], "fail")
        self.assertEqual(checks["rtsp"]["status"], "fail")
        self.assertIn("Camera Account", checks["rtsp"]["fix"])
        self.assertEqual(checks["onvif"]["status"], "skip")
        self.assertEqual(checks["go2rtc-api"]["status"], "warn")
        self.assertEqual(checks["go2rtc-api"]["fix"], "opticnerve go2rtc start")
        self.assertEqual(checks["elevenlabs"]["status"], "fail")
        self.assertEqual(checks["ollama"]["status"], "warn")
        self.assertEqual(checks["ollama"]["fix"], "ollama pull qwen3:8b")
        self.assertEqual(checks["stt-health"]["status"], "ok")
        self.assertIn("large-v3", checks["stt-health"]["message"])
        self.assertNotIn("camera-pass", json.dumps(report))
        self.assertNotIn("eleven-key", json.dumps(report))

    def test_live_checks_pass_against_healthy_services(self):
        def healthy_get(url, headers=None, auth=None, timeout=None):
            if url.endswith("/api"):
                return FakeResponse(200, {"version": "1.9.14"})
            if url.endswith("/api/streams"):
                return FakeResponse(200, {"tapo_cam": {}, "tapo_cam_sub": {}})
            if url.endswith("/api/tags"):
                return FakeResponse(200, {"models": [{"name": "qwen3:8b"}]})
            raise AssertionError(f"unexpected URL {url}")

        probe_info = {"streams": [{"codec_type": "video", "codec_name": "h264", "width": 2304, "height": 1296}]}
        with fake_tools(), temp_home(CAMERA_ENV):
            with (
                patch("opticnerve.doctor.socket.create_connection", return_value=contextlib.nullcontext()),
                patch("opticnerve.doctor.probe", return_value=probe_info),
                patch("opticnerve.doctor.get_onvif_services", return_value=(MagicMock(), MagicMock(token="profile_1"))),
                patch("opticnerve.doctor.requests.get", side_effect=healthy_get),
            ):
                checks = by_id(doctor.run_doctor(Config.load, live=True)["checks"])
        for check_id in ("rtsp-port", "onvif-port", "rtsp", "onvif", "go2rtc-api", "ollama"):
            self.assertEqual(checks[check_id]["status"], "ok", checks[check_id])
        self.assertIn("h264 2304x1296", checks["rtsp"]["message"])
        self.assertIn("profile_1", checks["onvif"]["message"])
        self.assertEqual(checks["elevenlabs"]["status"], "skip")
        self.assertEqual(checks["stt-health"]["status"], "skip")

    def test_live_camera_checks_skip_without_camera_config(self):
        with fake_tools(), temp_home():
            with patch("opticnerve.doctor.socket.create_connection") as connect:
                checks = doctor.camera_live_checks(Config.load())
        connect.assert_not_called()
        self.assertEqual({item["status"] for item in checks}, {"skip"})

    def test_redact_removes_raw_and_url_encoded_secrets(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_CAMERA_PASSWORD": "p@ss word"}):
            secrets = Config.load().secret_values()
        [item] = doctor.redact([doctor.check("x", "fail", "saw p@ss word and p%40ss%20word")], secrets)
        self.assertEqual(item["message"], "saw *** and ***")

    def test_every_configured_api_key_is_a_known_secret(self):
        keys = {
            "ELEVENLABS_API_KEY": "eleven-secret-1",
            "OPENAI_API_KEY": "openai-secret-1",
            "DEEPGRAM_API_KEY": "deepgram-secret-1",
            "GEMINI_API_KEY": "gemini-secret-1",
            "XAI_API_KEY": "xai-secret-1",
            "PICOVOICE_ACCESS_KEY": "picovoice-secret-1",
            "OPTICNERVE_MIND_API_KEY": "mind-secret-1",
        }
        with temp_home(keys):
            secrets = Config.load().secret_values()
        for value in keys.values():
            self.assertIn(value, secrets)


class DoctorCommandTests(unittest.TestCase):
    def run_cli(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(argv)
        return exit_code, stdout.getvalue()

    def test_exit_code_is_1_when_a_check_fails_and_json_has_the_report_shape(self):
        with fake_tools(), temp_home():
            exit_code, output = self.run_cli(["doctor", "--json"])
            home = paths.home()
        self.assertEqual(exit_code, 1)
        report = json.loads(output)
        self.assertEqual(set(report), {"home", "checks", "summary"})
        self.assertEqual(report["home"], str(home))
        self.assertEqual(set(report["summary"]), set(doctor.STATUSES))
        self.assertGreaterEqual(report["summary"]["fail"], 1)
        for item in report["checks"]:
            self.assertEqual(set(item), {"id", "status", "message", "fix"})
            self.assertIn(item["status"], doctor.STATUSES)

    def test_exit_code_is_0_without_failures(self):
        with fake_tools(), temp_home(CAMERA_ENV) as home:
            (home / ".env").write_text("", encoding="utf-8")
            exit_code, output = self.run_cli(["doctor"])
        self.assertEqual(exit_code, 0, output)
        self.assertIn("[ OK ] camera", output)
        self.assertIn("doctor --live", output)

    def test_human_output_shows_the_fix(self):
        with fake_tools(), temp_home():
            exit_code, output = self.run_cli(["doctor"])
        self.assertEqual(exit_code, 1)
        camera_line = next(line for line in output.splitlines() if "camera" in line and "FAIL" in line)
        self.assertTrue(camera_line.startswith("[FAIL] camera"))
        self.assertTrue(camera_line.endswith("-> fix: opticnerve setup"))
        self.assertIn("1 fail", output)

    def test_global_overrides_reach_the_checks(self):
        with fake_tools(), temp_home(CAMERA_ENV):
            exit_code, output = self.run_cli(["--speech", "voice", "doctor", "--json"])
        self.assertEqual(exit_code, 1)
        self.assertEqual(by_id(json.loads(output)["checks"])["speech"]["status"], "fail")


if __name__ == "__main__":
    unittest.main()
