import hashlib
import io
import json
import os
import ssl
import threading
import unittest
from dataclasses import replace
from http.client import HTTPSConnection
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from opticnerve import alerts, go2rtc_manager, memory, models, paths, people, pin, secret_store
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.panel import devices, tls
from opticnerve.panel.control import PanelControl, PanelError
from opticnerve.panel.server import _HTTP, CSP, PanelServer

from .helpers import FakeKeyring, here_now, temp_home


class AddressTests(unittest.TestCase):
    def test_local_clients_only(self):
        for address in (
            "127.0.0.2",
            "10.1.2.3",
            "172.31.1.2",
            "192.168.1.2",
            "169.254.1.2",
            "::1",
            "fd00::1",
            "fe80::1",
            "::ffff:192.168.1.2",
        ):
            self.assertTrue(tls.local_client(address), address)
        for address in ("8.8.8.8", "172.32.1.2", "0.0.0.0", "224.1.2.3", "192.0.2.1", "2001:db8::1", "::", "::ffff:8.8.8.8"):
            self.assertFalse(tls.local_client(address), address)

    def test_container_requires_address_and_certificate_tracks_address(self):
        from cryptography import x509

        with temp_home({"container": "test"}) as folder:
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_PANEL_ADDRESS"):
                tls.address()
            with patch.dict(os.environ, {"OPTICNERVE_PANEL_ADDRESS": "0.0.0.0"}), self.assertRaises(ConfigError):
                tls.address()
            tls.context("192.168.1.5")
            path = folder / "panel" / "https.pem"
            first = x509.load_pem_x509_certificate(path.read_bytes())
            tls.context("192.168.1.5")
            self.assertEqual(first, x509.load_pem_x509_certificate(path.read_bytes()))
            tls.context("192.168.1.6")
            self.assertNotEqual(first, x509.load_pem_x509_certificate(path.read_bytes()))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with temp_home({"OPTICNERVE_PANEL_ADDRESS": "127.0.0.1"}) as folder:
            tls.context("127.0.0.1")
            cls._loopback_pem = (folder / "panel" / "https.pem").read_bytes()

    def setUp(self):
        self.folder = self.enterContext(temp_home({"OPTICNERVE_PANEL_ADDRESS": "127.0.0.1", alerts.TOKEN: ""}))
        pem_path = self.folder / "panel" / "https.pem"
        pem_path.parent.mkdir(parents=True, exist_ok=True)
        pem_path.write_bytes(self._loopback_pem)
        orig_hash = pin.hash_pin
        self.enterContext(patch.object(pin, "hash_pin", lambda value, iterations=1000: orig_hash(value, iterations=iterations)))
        serve_forever = _HTTP.serve_forever
        self.enterContext(
            patch.object(_HTTP, "serve_forever", lambda server, poll_interval=0.01: serve_forever(server, poll_interval))
        )
        self.config = Config.load()
        self.owner = people.panel_owner("Sam", here_now())
        face = [[1.0] + [0.0] * (people.EMBEDDING_SIZE - 1)]
        self.member = people.save_person("Alex", "member", ["home"], face, here_now())
        self.control = Mock(spec=PanelControl)
        self.control.mode = "companion"
        self.server = PanelServer(self.config, self.control, product=None)
        with patch.object(tls, "port", return_value=0):
            self.server.start()
        self.addCleanup(self.server.close)
        # Trust only the certificate just created in this test home; verify the loopback SAN.
        self.ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.ssl.load_verify_locations(cafile=str(self.folder / "panel" / "https.pem"))

    def request(self, method, path, data=None, cookie=None, headers=None):
        conn = HTTPSConnection("127.0.0.1", self.server.http.server_port, context=self.ssl, timeout=4)
        request_headers = {"Origin": self.server.origin, "X-Panel": "1"}
        if isinstance(data, dict):
            data = json.dumps(data)
            request_headers["Content-Type"] = "application/json"
        if cookie:
            request_headers["Authorization"] = "Bearer " + cookie
        request_headers.update(headers or {})
        try:
            conn.request(method, path, body=data, headers={k: v for k, v in request_headers.items() if v is not None})
            response = conn.getresponse()
            body = response.read()
            if response.headers.get_content_type() == "application/json":
                body = json.loads(body)
            return response.status, body, response.headers
        finally:
            conn.close()

    def pair(self, person):
        code, _ = devices.invite(person.id, "A browser", "home")
        status, me, headers = self.request("POST", "/api/pair", {"code": code})
        self.assertEqual(status, 200)
        self.assertEqual(me["result"]["viewer"]["person_id"], person.id)
        self.assertNotIn("Set-Cookie", headers)
        return me["token"]

    def call(self, cookie, method, **params):
        status, body, _ = self.request("POST", "/api/call/" + method, params, cookie)
        return status, body.get("result") if status == 200 else body["error"]

    def test_static_brand_headers_and_browser_get(self):
        web = self.folder / "web"
        web.mkdir()
        (web / "index.html").write_text("Hello")
        (web / "app.1a2b3c4d.js").write_text("export {}")
        with patch("opticnerve.panel.server.WEB", web):
            for url in ("/", "/pair"):
                status, data, headers = self.request("GET", url)
                self.assertEqual((status, data), (200, b"Hello"))
                self.assertEqual(headers["Cache-Control"], "no-cache")
                self.assertEqual(headers["Content-Security-Policy"], CSP)
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
                self.assertEqual(headers["Referrer-Policy"], "no-referrer")
                self.assertIn("microphone=(self)", headers["Permissions-Policy"])
            self.assertIn("immutable", self.request("GET", "/app.1a2b3c4d.js")[2]["Cache-Control"])
            self.assertEqual(self.request("GET", "/missing")[0], 404)
        status, brand, _ = self.request("GET", "/api/brand", headers={"Origin": None, "Sec-Fetch-Site": "same-origin"})
        self.assertEqual((status, brand), (200, {"product": "opticnerve", "theme": None, "languages": ["es", "en"]}))
        theme = {"accent": "#122233", "accent_ink": "#ffffff"}
        self.server.product = SimpleNamespace(name="Test home", panel={"theme": theme})
        self.assertEqual(self.request("GET", "/api/brand")[1]["theme"], theme)
        for headers in ({"Origin": None}, {"Origin": "https://other.local"}, {"X-Panel": None}, {"Host": "other.local"}):
            self.assertEqual(self.request("GET", "/api/brand", headers=headers)[0], 403)
        self.assertEqual(
            self.request("POST", "/api/call/me", {}, headers={"Origin": None, "Sec-Fetch-Site": "same-origin"})[0], 403
        )
        self.assertEqual(self.call(None, "me")[0], 401)

    def test_membership_roles_and_control_calls(self):
        cookie = self.pair(self.member)
        self.control.chat.return_value = {"reply": "Hello"}
        status, result = self.call(cookie, "chat", text="Hello")
        self.assertEqual((status, result), (200, {"reply": "Hello"}))
        self.assertEqual(self.control.chat.call_args.args[0].person_id, self.member.id)
        self.assertEqual(self.call(cookie, "routine")[0], 403)
        self.control.routine.assert_not_called()
        self.assertEqual(self.call(cookie, "facts", person_id=self.owner.id)[0], 403)
        self.assertEqual(self.call(cookie, "settings")[0], 403)
        self.assertEqual(self.call(cookie, "pin_unlock", pin="1234")[0], 403)
        self.assertEqual([p["id"] for p in self.call(cookie, "people")[1]], [self.member.id])
        self.assertEqual(self.call(cookie, "chat", text=1)[0], 400)
        self.assertEqual(self.call(cookie, "chat", text="Hello", viewer={})[0], 400)
        self.assertEqual(self.call(cookie, "frame", camera="hall")[0], 404)
        self.control.frame.return_value = b"jpeg"
        self.assertEqual(self.request("GET", "/api/frame?camera=hall", cookie=cookie)[:2], (200, b"jpeg"))
        self.control.frame.side_effect = PanelError("unavailable")
        self.assertEqual(self.request("GET", "/api/frame?camera=hall", cookie=cookie)[0], 503)
        self.assertEqual(self.request("GET", "/api/clip?id=noise", cookie=cookie)[0], 403)
        self.control.transcribe.return_value = {"text": "Hello"}
        self.assertEqual(
            self.request("POST", "/api/transcribe", b"speech", cookie, {"Content-Type": "audio/webm;codecs=opus"})[0], 200
        )
        self.assertEqual(self.request("POST", "/api/transcribe", b"x", cookie, {"Content-Type": "text/plain"})[0], 400)
        # Moving someone out of the place ends access even with a previously valid cookie.
        path = people.people_dir() / self.member.id / people.PERSON_FILE
        row = json.loads(path.read_bytes())
        row["places"] = ["office"]
        path.write_text(json.dumps(row))
        self.assertEqual(self.call(cookie, "me")[0], 403)

    def test_device_pin_window_shared_lockout_rotation_and_revocation(self):
        first, second = self.pair(self.owner), self.pair(self.owner)
        secret_store.save(pin.PIN_SECRET, pin.hash_pin("1234", iterations=1000))
        self.assertEqual(
            self.call(first, "update_settings", changes={"privacy": {"keep_sounds": True}})[1]["code"], "pin_required"
        )
        self.assertEqual(self.call(first, "pin_unlock", pin="5678")[1]["tries_left"], 2)
        self.assertEqual(pin.verify("5678")["tries_left"], 1)
        self.assertEqual(self.call(first, "pin_unlock", pin="5678")[0], 423)
        pin.unlock()
        self.assertEqual(self.call(first, "pin_unlock", pin="1234")[0], 200)
        status, invite = self.call(first, "add_device", person_id=self.member.id, label="Tablet")
        self.assertEqual(status, 200)
        self.assertEqual(invite["url"], self.server.origin + "/pair#" + invite["code"])
        status, svg, headers = self.request("GET", invite["qr"], cookie=first)
        self.assertEqual((status, headers["Content-Type"]), (200, "image/svg+xml"))
        self.assertIn(b"<svg", svg)
        self.assertEqual(self.call(second, "add_device", person_id=self.member.id, label="Tablet")[1]["code"], "pin_required")
        self.assertEqual(self.call(first, "set_secret", name="OPENAI_API_KEY", value="test-local-only"), (200, None))
        self.assertNotIn("test-local-only", str(self.call(first, "settings")))
        before = devices.time.time()
        with patch.object(devices.time, "time", return_value=before + 301):
            self.assertIsNone(self.call(first, "me")[1]["pin"]["unlocked_until"])
        secret_store.save(pin.PIN_SECRET, pin.hash_pin("4321", iterations=1000))
        self.assertEqual(self.call(first, "set_secret", name="OPENAI_API_KEY", value="changed")[1]["code"], "pin_required")
        device_id = next(row["id"] for row in self.call(second, "devices")[1] if row["this"])
        self.assertEqual(self.call(first, "revoke_device", device_id=device_id), (200, None))
        self.assertEqual(self.call(second, "me")[0], 401)

    def test_set_pin_keeps_only_the_changing_device_unlocked(self):
        owner, other = self.pair(self.owner), self.pair(self.owner)
        self.assertEqual(self.call(owner, "set_pin", pin="123")[1]["code"], "invalid")
        status, me = self.call(owner, "set_pin", pin="1234")
        self.assertEqual(status, 200)
        self.assertIsNotNone(me["pin"]["unlocked_until"])
        self.assertEqual(self.call(other, "set_pin", pin="5555")[1]["code"], "pin_required")
        self.assertEqual(self.call(other, "pin_unlock", pin="1234")[0], 200)
        status, me = self.call(owner, "set_pin", pin="4567")
        self.assertEqual((status, me), self.call(owner, "me"))
        self.assertIsNone(self.call(other, "me")[1]["pin"]["unlocked_until"])

    def test_mind_and_voice_are_the_saved_startup_choices(self):
        owner = self.pair(self.owner)
        self.server.config = replace(self.config, panel_mind="chatgpt")
        settings = self.call(owner, "settings")[1]
        self.assertIsNone(settings["brains"]["mind"])
        self.assertIn("ollama", settings["choices"]["mind"])
        self.assertIn("openai", settings["choices"]["voice"])
        brains = {"mind": "ollama", "voice": "openai", "voice_name": "marin"}
        status, updated = self.call(owner, "update_settings", changes={"brains": brains})
        self.assertEqual((status, updated["brains"], updated["restart"]), (200, brains, True))
        self.assertEqual(Config.load().panel_mind, "ollama")
        self.assertEqual(self.call(owner, "update_settings", changes={"brains": {"voice": "elevenlabs"}})[0], 400)
        cleared = self.call(owner, "update_settings", changes={"brains": {"mind": None, "voice_name": None}})[1]
        self.assertEqual(cleared["brains"], {"mind": None, "voice": "openai", "voice_name": None})

    def test_discovery_and_verified_camera_profile(self):
        owner = self.pair(self.owner)
        paths.cameras_file().write_text(json.dumps({"hall": {"place": "home", "host": "192.168.1.5"}, "_note": "keep"}))
        devices_found = [
            {"name": "Hall", "host": "192.168.1.5", "hardware": "Tapo C200"},
            {"name": "Camera", "host": "other.example", "address": "192.168.1.7"},
        ]
        with patch("opticnerve.discovery.discover", return_value={"devices": devices_found}):
            rows = self.call(owner, "discover_cameras")[1]
        self.assertEqual(
            [(r["host"], r["model"], r["added"]) for r in rows], [("192.168.1.5", "C200", True), ("192.168.1.7", None, False)]
        )
        params = dict(host="192.168.1.7", user="camera-user", password="private-example", model="C210", room="Hall")
        with patch("opticnerve.doctor.check_tcp", return_value={"status": "ok"}), patch("opticnerve.doctor.check_onvif") as login:
            login.return_value = {"status": "fail"}
            self.assertEqual(self.call(owner, "add_camera", **params)[1]["code"], "invalid")
            self.assertFalse((self.folder / "hall-2.pass.txt").exists())
            login.return_value = {"status": "ok"}
            status, camera = self.call(owner, "add_camera", **params)
        self.assertEqual(
            (status, camera), (200, {"name": "hall-2", "profile": "hall-2", "room": "Hall", "model": "C210", "restart": True})
        )
        checked = login.call_args.args[0]
        self.assertEqual(
            (checked.host, checked.camera_user, checked.camera_password), (params["host"], params["user"], params["password"])
        )
        self.assertIn({k: v for k, v in camera.items() if k != "restart"}, self.call(owner, "settings")[1]["cameras"])
        self.assertNotIn(params["password"], paths.cameras_file().read_text())
        self.assertEqual(Config.load("hall-2").camera_password, params["password"])

    def test_camera_password_in_the_selected_keyring(self):
        owner = self.pair(self.owner)
        keyring = FakeKeyring()
        with (
            patch.dict(os.environ, {secret_store.STORE_ENV: "keyring"}),
            patch.object(secret_store, "system_keyring", return_value=keyring),
            patch("opticnerve.doctor.check_tcp", return_value={"status": "ok"}),
            patch("opticnerve.doctor.check_onvif", return_value={"status": "ok"}),
        ):
            status, camera = self.call(
                owner, "add_camera", host="192.168.1.20", user="test", password="own-password", room="Kitchen", model="C200"
            )
            self.assertEqual(status, 200)
            self.assertEqual(Config.load(camera["profile"]).camera_password, "own-password")
            self.assertEqual(keyring.names(), [secret_store.profile_secret_name("kitchen")])
        self.assertFalse(list(self.folder.glob("*.pass.txt")))

    def test_advanced_audio_hearing_and_relay(self):
        owner = self.pair(self.owner)
        self.call(owner, "set_secret", name="DEEPGRAM_API_KEY", value="fake-key")
        status, advanced = self.call(owner, "advanced")
        self.assertEqual(status, 200)
        self.assertIn("aec-nvidia", advanced["audio"]["processing_modes"])
        self.assertIn("non-commercial", next(r for r in advanced["models"] if r["name"] == "face-arcface")["license"])
        backends = {r["id"]: r for r in advanced["hearing"]["backends"]}
        self.assertTrue(backends["deepgram"]["ready"])
        self.assertTrue(backends["local-whisper"]["problem"])
        self.assertEqual(advanced["relay"], {"installed": False, "running": False, "version": None})
        changes = {"audio": {"mic_gain_db": -4.5, "processing": "aec-nvidia"}, "hearing": {"backend": "deepgram"}}
        status, advanced = self.call(owner, "update_advanced", changes=changes)
        self.assertEqual((status, advanced["audio"]["processing"], advanced["restart"]), (200, "aec-nvidia", True))
        fresh = Config.load()
        self.assertEqual((fresh.mic_gain_db, fresh.stt_backend), (-4.5, "deepgram"))
        self.assertEqual(self.call(owner, "update_advanced", changes={"audio": {"mic_gain_db": 31}})[1]["code"], "invalid")
        binary = go2rtc_manager.installed_binary_path()
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"simulated relay")
        with (
            patch.object(go2rtc_manager, "start") as start,
            patch.object(go2rtc_manager, "binary_version", return_value="test-version") as version,
        ):
            self.assertEqual(self.call(owner, "relay", action="install")[0], 400)
            status, result = self.call(owner, "relay", action="start")
            self.assertEqual((status, result["relay"]["installed"], result["relay"]["version"]), (200, True, "test-version"))
            version.assert_called_once_with(binary)
            start.assert_called_once_with(self.config)

    def test_background_model_download_reports_progress_busy_and_failure(self):
        owner = self.pair(self.owner)
        started, finish = threading.Event(), threading.Event()
        worker = []

        def fetch(name, *, progress):
            worker.append(threading.current_thread())
            progress(0.5)
            started.set()
            finish.wait(4)
            raise RuntimeError("Downloading the test model failed with HTTP 503: https://example.invalid/file")

        with patch.object(models, "fetch_model", side_effect=fetch):
            try:
                status, _ = self.call(owner, "fetch_model", name="face-yunet")
                self.assertEqual(status, 200)
                self.assertTrue(started.wait(2))
                self.assertEqual(self.call(owner, "fetch_model", name="face-arcface")[1]["code"], "busy")
                row = next(r for r in self.call(owner, "advanced")[1]["models"] if r["name"] == "face-yunet")
                self.assertEqual((row["state"], row["progress"]), ("downloading", 0.5))
            finally:
                finish.set()
                if worker:
                    worker[0].join(3)
            row = next(r for r in self.call(owner, "advanced")[1]["models"] if r["name"] == "face-yunet")
            self.assertEqual((row["state"], row["error"]), ("failed", "The model server returned HTTP 503."))

    def test_finished_model_is_installed_and_verified(self):
        owner = self.pair(self.owner)
        payload = b"small model"
        model = replace(models.MODELS["face-yunet"], size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        workers = []
        started = threading.Event()

        def fetch(name, *, progress):
            workers.append(threading.current_thread())
            started.set()
            models.models_dir().mkdir()
            (models.models_dir() / model.filename).write_bytes(payload)
            progress(1)

        with patch.dict(models.MODELS, {model.name: model}), patch.object(models, "fetch_model", side_effect=fetch):
            self.assertEqual(self.call(owner, "fetch_model", name=model.name)[0], 200)
            self.assertTrue(started.wait(2))
            workers[0].join(3)
            row = next(r for r in self.call(owner, "advanced")[1]["models"] if r["name"] == model.name)
            self.assertEqual((row["state"], row["progress"], row["error"]), ("installed", None, None))

    def test_link_private_chat_in_spanish_and_report_last_send_error(self):
        owner = self.pair(self.owner)
        self.assertEqual(self.call(owner, "link_alerts")[1]["code"], "unavailable")
        self.assertEqual(self.call(owner, "test_alert")[1]["code"], "unavailable")
        self.call(owner, "set_secret", name=alerts.TOKEN, value="123:test-secret")
        self.call(owner, "update_settings", changes={"language": "es"})
        sent, updates = [], []

        def telegram(request, *, timeout):
            self.assertLessEqual(timeout, 5)
            method = request.full_url.rsplit("/", 1)[1]
            if method == "getMe":
                result = {"username": "test_bot"}
            elif method == "getUpdates":
                result = updates
            else:
                self.assertEqual(method, "sendMessage")
                sent.append(json.loads(request.data))
                result = {"message_id": 1}
            return io.BytesIO(json.dumps({"ok": True, "result": result}).encode())

        with patch.object(alerts, "urlopen", side_effect=telegram):
            self.assertEqual(self.call(owner, "link_alerts")[0], 200)
            with patch.object(alerts.time, "time", return_value=alerts.time.time() + 601):
                self.assertEqual(self.call(owner, "finish_alerts_link")[1]["code"], "not_found")
            _, link = self.call(owner, "link_alerts")
            self.assertEqual(link["bot"], "test_bot")
            text = "/start " + link["code"]
            chat = {"type": "private", "id": 42, "first_name": "Sam"}
            updates.extend(
                [{"message": {"text": text, "chat": {**chat, "type": "group"}}}, {"message": {"text": text + " ", "chat": chat}}]
            )
            self.assertEqual(self.call(owner, "finish_alerts_link")[1]["code"], "not_found")
            updates.append({"message": {"text": text, "chat": chat}})
            status, linked = self.call(owner, "finish_alerts_link")
            self.assertEqual(
                (status, linked), (200, {"chat": "Sam", "last_error": None, "kinds": dict.fromkeys(alerts.KINDS, True)})
            )
            self.assertEqual(self.call(owner, "finish_alerts_link")[1]["code"], "not_found")
            with patch.object(
                alerts, "urlopen", side_effect=HTTPError("https://example.invalid", 403, "123:test-secret", {}, None)
            ):
                error = self.call(owner, "test_alert")[1]
                self.assertEqual(error["code"], "unavailable")
                self.assertNotIn("test-secret", error["message"])
                self.assertEqual(self.call(owner, "settings")[1]["alerts"]["last_error"], error["message"])
            self.assertEqual(self.call(owner, "test_alert"), (200, None))
            self.assertEqual(sent, [{"chat_id": 42, "text": alerts.MESSAGES["es"][kind]} for kind in ("linked", "test")])
            changed = self.call(owner, "update_settings", changes={"alerts": {"kinds": {"noise": False}}})[1]
            self.assertFalse(changed["restart"])
            self.assertFalse(changed["alerts"]["kinds"]["noise"])
            self.assertIsNone(changed["alerts"]["last_error"])

    def test_family_settings_and_doctor(self):
        from opticnerve import paths

        paths.cameras_file().write_text(json.dumps({"hall": {"room": "Hall", "place": "home"}, "_comment": "keep"}))
        owner, member = self.pair(self.owner), self.pair(self.member)
        fact = memory.add_fact(self.member.id, "home", "Tea", explicit=True, source=(self.member.id, "member"), camera="")
        self.assertEqual(self.call(member, "facts", person_id=self.member.id)[1][0]["id"], fact.id)
        self.assertEqual(self.call(member, "forget_fact", person_id=self.member.id, fact_id=fact.id), (200, None))
        self.assertEqual(self.call(member, "facts", person_id=self.member.id)[1], [])
        self.assertEqual(self.call(member, "forget_fact", person_id=self.member.id, fact_id=fact.id)[0], 404)
        # What was said at another place stays there, even for the owner's device paired here.
        away = memory.add_fact(self.member.id, "office", "Coffee", explicit=True, source=(self.member.id, "member"), camera="")
        self.assertEqual(self.call(owner, "facts", person_id=self.member.id)[1], [])
        self.assertEqual(self.call(owner, "forget_fact", person_id=self.member.id, fact_id=away.id)[0], 404)
        self.assertFalse(
            self.call(member, "set_switches", person_id=self.member.id, switches={"remember": False, "recognize": False})[1][
                "switches"
            ]["remember"]
        )
        self.assertNotIn(self.member.id, [p.id for p in people.people_at("home")])
        with self.assertRaises(memory.Refused):
            memory.add_fact(self.member.id, "home", "Tea", explicit=True, source=(self.member.id, "member"), camera="")
        changes = {
            "volume": 45,
            "pet_name": "Pip",
            "language": "es",
            "babble": True,
            "quiet_hours": "22:00-07:00",
            "privacy": {"keep_sounds": True},
            "cameras": [{"name": "hall", "room": "Kitchen"}],
        }
        status, result = self.call(owner, "update_settings", changes=changes)
        self.assertEqual(status, 200)
        self.assertTrue(result["restart"])
        self.assertTrue(result["privacy"]["keep_sounds"])
        fresh = Config.load("hall")
        self.assertEqual((fresh.room, fresh.pet_name, fresh.speaker_volume, fresh.keep_sounds), ("Kitchen", "Pip", 0.45, True))
        self.assertEqual(json.loads(paths.cameras_file().read_bytes())["_comment"], "keep")
        self.assertEqual(self.call(owner, "update_settings", changes={"volume": 60, "quiet_hours": "wrong"})[0], 400)
        self.assertEqual(self.call(owner, "settings")[1]["volume"], 45)
        with patch("opticnerve.doctor.run_doctor", return_value={"checks": [{"id": "camera", "status": "ok"}]}) as check:
            self.assertEqual(self.call(owner, "check")[1]["checks"][0]["id"], "camera")
            self.assertTrue(check.call_args.kwargs["live"])
        self.assertEqual(self.call(owner, "delete_person", person_id=self.member.id), (200, None))
        self.assertEqual(self.call(member, "me")[0], 401)
