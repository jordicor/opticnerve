"""Family, consent, settings and device methods of the local home panel."""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import unicodedata
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import PureWindowsPath
from urllib.parse import urlsplit

from .. import alerts, discovery, doctor, go2rtc_manager, local_whisper, memory, models, paths, people, secret_store, setup_wizard
from .. import pin as owner_pin
from ..config import (
    ELEVENLABS_VOICE_ID_RE,
    REALTIME_PROVIDERS,
    STT_BACKENDS,
    Config,
    boolean_value,
    camera_place,
    camera_room,
    load_camera_profiles,
    quiet_hours_value,
)
from ..envfile import read_env_file, update_env_file
from ..errors import ConfigError
from ..files import exclusive_lock, try_lock, write_atomic
from ..hub import ENV_CAMERA
from ..mind.brain import MIND_BRAINS
from ..personas import active_persona, list_personas, load_persona, pet_name
from ..products import ProductProfile
from ..realtime import processing
from . import devices, tls
from .control import PanelError, Viewer

PRIVACY = ("panorama", "keep_sounds", "share_images")
TEXT_SETTINGS = {
    "pet_name": setup_wizard.validate_pet_name,
    "persona": setup_wizard.validate_persona,
    "language": setup_wizard.validate_language,
}
SECRET_LABELS = {
    "OPTICNERVE_CAMERA_PASSWORD": "Camera account password",
    "OPTICNERVE_CLOUD_PASSWORD": "Camera cloud password",
    "ELEVENLABS_API_KEY": "ElevenLabs API key",
    "OPENAI_API_KEY": "OpenAI API key",
    "DEEPGRAM_API_KEY": "Deepgram API key",
    "GEMINI_API_KEY": "Gemini API key",
    "XAI_API_KEY": "xAI API key",
    "PICOVOICE_ACCESS_KEY": "Picovoice access key",
    "AURVEK_DEVICE_TOKEN": "Aurvek device token",
    "OPTICNERVE_MIND_API_KEY": "Mind API key",
    alerts.TOKEN: "Telegram bot token",
}


def settings_lock():
    folder = paths.home() / "panel"
    folder.mkdir(parents=True, exist_ok=True)
    return exclusive_lock(folder / "settings.lock", 5, lambda: PanelError("busy", "Settings are being changed."))


def boolean(value) -> bool:
    if type(value) is not bool:
        raise PanelError("invalid", "Use true or false for this switch.")
    return value


def short_text(value) -> str:
    if not isinstance(value, str) or (value and not value.isprintable()):
        raise PanelError("invalid", "Use a single line of text.")
    return value


def fields(value, allowed):
    if not isinstance(value, dict) or value.keys() - set(allowed):
        raise PanelError("invalid", "Choose editable settings only.")
    return value


def camera_row(name, profile, place):
    return {
        "name": name,
        "profile": name,
        "room": camera_room(name, profile, place),
        "model": str(profile.get("model") or "C210").upper(),
    }


def restore_file(path, original):
    if original is None:
        path.unlink(missing_ok=True)
    else:
        write_atomic(path, original)


def download_state_lock(path):
    # On Windows an open reader prevents replacement. Hold this only for the small progress file.
    return exclusive_lock(path.with_suffix(".status.lock"), 5, lambda: PanelError("busy", "The download status is busy."))


def download_states(path, *, interrupted=False):
    with download_state_lock(path):
        jobs = json.loads(path.read_bytes()) if path.is_file() else {}
        if not interrupted and any(job["state"] == "downloading" for job in jobs.values()):
            with path.with_suffix(".lock").open("a+b") as handle:
                interrupted = try_lock(handle)
    if interrupted:
        for job in jobs.values():
            if job["state"] == "downloading":
                job.update(state="failed", progress=None, error="The download was interrupted.")
    return jobs


def download_error(exc):
    message = str(exc)
    if "SHA-256 mismatch" in message:
        return "The downloaded model did not pass its file check."
    http = re.search(r"\bHTTP (\d{3})\b", message)
    if http:
        return f"The model server returned HTTP {http[1]}."
    if isinstance(exc, PermissionError):
        return "The model folder is not writable."
    if isinstance(exc, OSError) and exc.errno is not None:
        return "Could not save the model. Check the available disk space."
    return "Could not download the model. Check the connection and try again."


def start_download(name):
    path = paths.runtime_dir() / "model-downloads.json"
    lock = path.with_suffix(".lock").open("a+b")
    try:
        if not try_lock(lock):
            raise PanelError("busy", "A model is already downloading.")
        jobs = download_states(path, interrupted=True)
        job = jobs[name] = {"state": "downloading", "progress": 0.0, "error": None}

        def save():
            with download_state_lock(path):
                write_atomic(path, json.dumps(jobs).encode())

        def progress(fraction):
            if int(fraction * 100) > int(job["progress"] * 100):
                job["progress"] = fraction
                save()

        def run():
            with lock:
                try:
                    models.fetch_model(name, progress=progress)
                except Exception as exc:
                    job.update(state="failed", progress=None, error=download_error(exc))
                else:
                    del jobs[name]
                save()

        save()
        threading.Thread(target=run, name="panel-model-download", daemon=True).start()
    except BaseException:
        lock.close()
        raise


class Home:
    def __init__(self, config: Config, origin: str, token: str, device: dict, viewer: Viewer, product: ProductProfile | None):
        self.config = config
        self.origin = origin
        self.token = token
        self.device = device
        self.viewer = viewer
        self.product = product

    def me(self):
        pin_hash = owner_pin.current()
        until = devices.unlocked_until(self.device, pin_hash)
        return {
            "viewer": asdict(self.viewer),
            "place": self.config.place,
            "pet_name": pet_name(self.config, active_persona(self.config)),
            "language": self.config.language,
            "pin": {"set": bool(pin_hash), "unlocked_until": devices.timestamp(until, self.config.time_zone) if until else None},
        }

    def require_pin(self):
        stored = owner_pin.current()
        if stored and not devices.unlocked_until(self.device, stored):
            raise devices.AccessError("pin_required")

    def pin_unlock(self, pin: str):
        checked = owner_pin.verify(pin)
        if checked["result"] in {"locked", "paused"}:
            raise devices.AccessError("pin_locked")
        if checked["result"] == "wrong":
            raise devices.AccessError("pin_wrong", tries_left=checked["tries_left"])
        until = devices.grant(self.token, checked["hash"])
        return {"unlocked_until": devices.timestamp(until, self.config.time_zone)}

    def set_pin(self, pin: str):
        with settings_lock():
            self.require_pin()
            try:
                digits = owner_pin.parse_pin(pin)
            except ConfigError:
                raise PanelError("invalid", "Enter a PIN with 4 to 8 digits.") from None
            owner_pin.set_pin(digits)
            stored = owner_pin.current()
            if not stored or not owner_pin.matches(digits, stored):
                raise PanelError("busy", "The PIN changed again. Unlock with the current PIN.")
            devices.grant(self.token, stored)
            self.device, self.viewer = devices.authenticate(self.token, self.config.place)
            return self.me()

    def target(self, person_id):
        if not self.viewer.owner and person_id != self.viewer.person_id:
            raise PanelError("not_allowed", "You may only change or read your own information.")
        return devices.eligible(person_id, self.config.place)

    def card(self, person, count):
        return {
            "id": person.id,
            "name": person.name,
            "role": person.role,
            "me": person.id == self.viewer.person_id,
            "switches": {"recognize": person.recognize, "remember": person.remember, "follow": person.follow},
            "face": bool(person.templates),
            "devices": count,
        }

    def people(self):
        counts = devices.counts(self.config.place)
        return [
            self.card(person, counts[person.id])
            for person in people.load_people()
            if person.at_home(self.config.place) and (self.viewer.owner or person.id == self.viewer.person_id)
        ]

    def set_switches(self, person_id: str, switches: dict):
        person = self.target(person_id)
        updated = people.set_switches(person.id, switches)
        return self.card(updated, devices.counts(self.config.place)[person.id])

    def facts(self, person_id: str):
        person = self.target(person_id)
        facts, _ = memory.active_facts(person.id, self.config.place)
        return [
            {
                "id": fact.id,
                "text": fact.text,
                "when": datetime.fromisoformat(fact.said_at).astimezone(self.config.time_zone).isoformat(),
            }
            for fact in facts
        ]

    def forget_fact(self, person_id: str, fact_id: str):
        person = self.target(person_id)
        scope, _ = memory.parse_fact_id(fact_id)
        if scope != person.id:
            raise PanelError("not_allowed", "This fact belongs to another store.")
        if self.viewer.owner:
            # A device opens only its own place: the owner's acts here like the owner at the CLI, on this place's facts.
            if fact_id not in {fact.id for fact in memory.active_facts(person.id, self.config.place)[0]}:
                raise PanelError("not_found", "There is no such fact.")
            audience = memory.Audience.owner(self.config)
        else:
            audience = memory.Audience(self.config.place, self.config.camera_profile, (person,))
        try:
            memory.forget(audience, fact_id)
        except memory.FactNotFound:
            raise PanelError("not_found", "There is no such fact.") from None

    def delete_person(self, person_id: str):
        person = self.target(person_id)
        memory.drop_person(person.id)
        people.delete_person(person.id)

    def devices(self):
        return devices.list_devices(self.config.place, self.device["id"], self.config.time_zone)

    def add_device(self, person_id: str, label: str):
        code, expires = devices.invite(person_id, label, self.config.place)
        return {
            "code": code,
            "url": f"{self.origin}/pair#{code}",
            "qr": f"/api/qr?code={code}",
            "expires_at": devices.timestamp(expires, self.config.time_zone),
        }

    def revoke_device(self, device_id: str):
        devices.revoke(device_id, self.config.place)

    def set_secret(self, name: str, value: str):
        if name not in secret_store.SECRET_NAMES or name == owner_pin.PIN_SECRET:
            raise PanelError("invalid", "Choose a secret from Settings.")
        if not value.strip() or not value.isprintable():
            raise PanelError("invalid", "Enter a nonempty, single-line secret.")
        with settings_lock():
            secret_store.save(name, value.strip())

    def link_alerts(self):
        return alerts.link(self.config.place)

    def finish_alerts_link(self):
        language = read_env_file(paths.env_file()).get("OPTICNERVE_LANGUAGE", self.config.language)
        return alerts.finish_link(self.config.place, language)

    def test_alert(self):
        language = read_env_file(paths.env_file()).get("OPTICNERVE_LANGUAGE", self.config.language)
        alerts.test_message(self.config.place, language)

    def check(self):
        report = doctor.run_doctor(lambda: self.config, live=True)
        return {"checks": [item for item in report["checks"] if item["status"] != "skip"]}

    def camera_hosts(self, profiles):
        hosts = {
            str(profile["host"]).lower()
            for name, profile in profiles.items()
            if profile.get("host") and camera_place(name, profile) == self.config.place
        }
        if camera_place("", {}) == self.config.place and os.getenv("OPTICNERVE_HOST"):
            hosts.add(os.environ["OPTICNERVE_HOST"].lower())
        return hosts

    def discover_cameras(self):
        added = self.camera_hosts(load_camera_profiles())
        try:
            found = discovery.discover()["devices"]
        except (OSError, RuntimeError):
            raise PanelError("unavailable", "Could not search the local network.") from None
        rows = {}
        for device in found:
            host = device.get("address") or device["host"]
            label = device.get("name") or device.get("hardware") or host
            match = re.search(r"\b(C210|C200)\b", f"{label} {device.get('hardware') or ''}", re.I)
            rows[host] = {
                "host": host,
                "name": label,
                "model": match[1].upper() if match else None,
                "added": host.lower() in added,
            }
        return list(rows.values())

    def add_camera(self, host: str, user: str, password: str, model: str, room: str):
        host = setup_wizard.validate_host(host)
        user = setup_wizard.validate_user(short_text(user))
        if not password or not password.isprintable() or password.strip() != password:
            raise PanelError("invalid", "Enter the camera account password without spaces at the ends.")
        if model not in ("C210", "C200"):
            raise PanelError("invalid", "Choose C210 or C200.")
        room = camera_room("camera", {"room": short_text(room)}, self.config.place)
        # Resolve once so only the local address we checked receives the camera credentials.
        try:
            addresses = socket.getaddrinfo(host, None, family=socket.AF_INET, type=socket.SOCK_STREAM)
        except OSError:
            raise PanelError("invalid", "Could not find that camera address.") from None
        if not addresses or not all(tls.local_client(row[4][0]) for row in addresses):
            raise PanelError("invalid", "Enter a camera address on the local network.")
        address = addresses[0][4][0]
        camera = replace(
            self.config,
            host=address,
            camera_model=model,
            camera_user=user,
            camera_password=password,
            onvif_port=2020,
            rtsp_port=554,
        )
        with settings_lock():
            path = paths.cameras_file()
            profiles = load_camera_profiles()
            hosts = self.camera_hosts(profiles)
            if host.lower() in hosts or address in hosts:
                raise PanelError("invalid", "This camera is already here.")
            other_hosts = {str(profile.get("host", "")).lower() for profile in profiles.values()}
            other_hosts.add(os.getenv("OPTICNERVE_HOST", "").lower())
            if host.lower() in other_hosts or address in other_hosts:
                raise PanelError("invalid", "This camera already belongs to another place.")
            if doctor.check_tcp("rtsp-port", "RTSP", address, camera.rtsp_port)["status"] != "ok":
                raise PanelError("invalid", "The camera's video port did not answer.")
            if doctor.check_onvif(camera)["status"] != "ok":
                raise PanelError("invalid", "The camera did not accept the ONVIF login. Check its account and address.")
            raw = json.loads(path.read_bytes()) if path.exists() else {}
            base = unicodedata.normalize("NFKD", room).encode("ascii", "ignore").decode().lower()
            base = re.sub("[^a-z0-9]+", "-", base).strip("-") or "camera"
            name, number = base, 1
            taken = {key.lower() for key in raw}
            store = secret_store.selected_store()
            while (
                name in taken
                or PureWindowsPath(name).is_reserved()
                or paths.camera_dir(name).exists()
                or (paths.home() / f"{name}.pass.txt").exists()
                or (store == "keyring" and secret_store.stored(secret_store.profile_secret_name(name), store))
            ):
                number += 1
                name = f"{base}-{number}"
            profile = {
                "host": address,
                "user": user,
                "model": model,
                "room": room,
                "place": self.config.place,
                "audio_source": "camera",
                "video_source": "camera",
                "onvif_port": camera.onvif_port,
                "rtsp_port": camera.rtsp_port,
            }
            key = secret_store.profile_secret_name(name)
            if store == "keyring":
                secret_store.save(key, password, store)
            else:
                password_file = paths.home() / f"{name}.pass.txt"
                write_atomic(password_file, password.encode())
                profile["password_file"] = password_file.name
            try:
                raw[name] = profile
                write_atomic(path, (json.dumps(raw, indent=2, ensure_ascii=False) + "\n").encode())
            except Exception:
                if store == "keyring":
                    secret_store.forget(key, store)
                else:
                    password_file.unlink()
                raise
        return {**camera_row(name, profile, self.config.place), "restart": True}

    def cameras(self, saved):
        cameras = [
            camera_row(name, profile, self.config.place)
            for name, profile in load_camera_profiles().items()
            if camera_place(name, profile) == self.config.place
        ]
        if not self.config.camera_profile or (camera_place("", {}) == self.config.place and os.environ.get("OPTICNERVE_HOST")):
            cameras.insert(
                0,
                {
                    "name": ENV_CAMERA,
                    # The camera of the .env file has no profile name of its own to show.
                    "profile": None,
                    "room": saved.get("OPTICNERVE_ROOM") or camera_room("", {}, self.config.place),
                    "model": (os.getenv("OPTICNERVE_CAMERA_MODEL") or "C210").upper(),
                },
            )
        return cameras

    def hearing(self, saved):
        config = self.config
        profile = config.whisper_profile
        whisper_problem = "Set up a local speech model."
        if profile:
            try:
                if local_whisper.cached_model(profile.model):
                    whisper_problem = None
                else:
                    whisper_problem = "Install the selected speech model."
            except (ImportError, OSError, ValueError):
                whisper_problem = "Check the local speech installation."
        try:
            url = urlsplit(saved.get("OPTICNERVE_STT_URL", config.stt_url))
            has_url = url.scheme in ("http", "https") and bool(url.hostname)
        except ValueError:
            has_url = False
        problems = {"local-whisper": whisper_problem, "local-http": None if has_url else "Set the speech server address."}
        store = secret_store.selected_store()
        for backend, label in (("openai", "OpenAI"), ("deepgram", "Deepgram"), ("elevenlabs", "ElevenLabs")):
            key = backend.upper() + "_API_KEY"
            ready = saved.get(key) or os.getenv(key) or (store == "keyring" and secret_store.stored(key, store))
            problems[backend] = None if ready else f"Add the {label} API key."
        return {
            "backend": saved.get("OPTICNERVE_STT_BACKEND", config.stt_backend),
            "backends": [{"id": key, "ready": problems[key] is None, "problem": problems[key]} for key in STT_BACKENDS],
        }

    def audio(self, saved, profile):
        camera = self.config.camera_profile
        gain = profile.get("mic_gain_db", saved.get("OPTICNERVE_MIC_GAIN_DB", self.config.mic_gain_db))
        return {
            "mic_gain_db": float(gain),
            "processing": processing.processing_mode(camera),
            "processing_modes": list(processing.MODES),
        }

    def advanced(self):
        saved = read_env_file(paths.env_file())
        camera = self.config.camera_profile
        profile = load_camera_profiles()[camera] if camera else {}
        downloads = download_states(paths.runtime_dir() / "model-downloads.json")
        model_rows = []
        for name in models.MODELS:
            status = models.model_status(name)
            state = {"missing": "missing", "ok": "installed", "changed": "failed"}[status["status"]]
            row = {
                "name": name,
                "purpose": status["purpose"],
                "license": status["license"],
                "size_mb": round(status["download_size"] / 1_000_000, 2),
                "state": state,
                "progress": None,
                "error": "The model file has changed." if state == "failed" else None,
            }
            if name in downloads and (state != "installed" or downloads[name]["state"] == "downloading"):
                row.update(downloads[name])
            model_rows.append(row)
        relay = go2rtc_manager.local_status(self.config)
        return {
            "audio": self.audio(saved, profile),
            "hearing": self.hearing(saved),
            "models": model_rows,
            "relay": {"installed": bool(relay["binary"]), "running": relay["running"], "version": relay["version"]},
        }

    def update_advanced(self, changes: dict):
        fields(changes, ("audio", "hearing"))
        audio = fields(changes.get("audio", {}), ("mic_gain_db", "processing"))
        hearing = fields(changes.get("hearing", {}), ("backend",))
        if "mic_gain_db" in audio and (type(audio["mic_gain_db"]) not in (int, float) or not -20 <= audio["mic_gain_db"] <= 30):
            raise PanelError("invalid", "Choose a microphone gain from -20 to 30 dB.")
        if "processing" in audio and audio["processing"] not in processing.MODES:
            raise PanelError("invalid", "Choose an audio processing mode from the list.")
        if "backend" in hearing and hearing["backend"] not in STT_BACKENDS:
            raise PanelError("invalid", "Choose a hearing option from the list.")
        camera = self.config.camera_profile
        with settings_lock():
            saved = read_env_file(paths.env_file())
            profile = load_camera_profiles()[camera] if camera else {}
            before = self.audio(saved, profile)
            env = {}
            originals = {}
            try:
                if "mic_gain_db" in audio and audio["mic_gain_db"] != before["mic_gain_db"]:
                    # A profile's explicit gain takes precedence over the shared microphone setting.
                    path = paths.cameras_file()
                    if "mic_gain_db" in profile:
                        original = path.read_bytes()
                        profiles = json.loads(original)
                        profiles[camera]["mic_gain_db"] = audio["mic_gain_db"]
                        write_atomic(path, (json.dumps(profiles, ensure_ascii=False, indent=2) + "\n").encode())
                        originals[path] = original
                    else:
                        env["OPTICNERVE_MIC_GAIN_DB"] = str(audio["mic_gain_db"])
                if "processing" in audio and audio["processing"] != before["processing"]:
                    path = paths.camera_runtime_file(processing.SETTINGS_FILE, camera)
                    original = path.read_bytes() if path.is_file() else None
                    processing.save_processing_mode(camera, audio["processing"])
                    originals[path] = original
                if "backend" in hearing and hearing["backend"] != saved.get("OPTICNERVE_STT_BACKEND", self.config.stt_backend):
                    env["OPTICNERVE_STT_BACKEND"] = hearing["backend"]
                if env:
                    update_env_file(paths.env_file(), env)
            except Exception:
                for path, original in originals.items():
                    restore_file(path, original)
                raise
        return {**self.advanced(), "restart": bool(env or originals)}

    def fetch_model(self, name: str):
        if name not in models.MODELS:
            raise PanelError("invalid", "Choose a model from the list.")
        start_download(name)
        return self.advanced()

    def relay(self, action: str):
        if action != "start":
            raise PanelError("invalid", "Choose Start for the audio relay.")
        try:
            with settings_lock():
                go2rtc_manager.start(self.config)
        except (ConfigError, RuntimeError, OSError):
            raise PanelError("unavailable", "The audio relay could not start. Check its installation and settings.") from None
        return self.advanced()

    def settings(self):
        config = self.config
        saved = read_env_file(paths.env_file())
        quiet = config.quiet_hours
        hours = "-".join(f"{minute // 60:02d}:{minute % 60:02d}" for minute in quiet) if quiet else None
        locations = secret_store.locations()["secrets"]
        persona = saved.get("OPTICNERVE_PERSONA", config.persona)
        name = saved.get("OPTICNERVE_PET_NAME", config.pet_name)
        if not name:
            name = self.product.default_name if self.product else load_persona(persona).default_name
        return {
            "pet_name": name,
            "persona": persona,
            "personas": [p["name"] for p in list_personas()],
            "language": saved.get("OPTICNERVE_LANGUAGE", config.language),
            "volume": max(5, round(float(saved.get("OPTICNERVE_SPEAKER_VOLUME", config.speaker_volume * 100)))),
            "babble": saved.get("OPTICNERVE_SPEECH", config.speech) == "babble",
            "quiet_hours": saved.get("OPTICNERVE_QUIET_HOURS", hours) or None,
            "privacy": {
                key: boolean_value(saved[f"OPTICNERVE_{key.upper()}"], key)
                if f"OPTICNERVE_{key.upper()}" in saved
                else getattr(config, key)
                for key in PRIVACY
            },
            "cameras": self.cameras(saved),
            "brains": {
                "mind": saved.get("OPTICNERVE_MIND", os.getenv("OPTICNERVE_MIND", "")).strip().lower() or None,
                "voice": saved.get("OPTICNERVE_REALTIME_PROVIDER", config.realtime_provider) or "gemini",
                "voice_name": saved.get("OPTICNERVE_REALTIME_VOICE", config.realtime_voice) or None,
            },
            "choices": {"mind": list(MIND_BRAINS), "voice": list(REALTIME_PROVIDERS)},
            "alerts": alerts.settings(config.place),
            "secrets": [{"name": name, "label": label, "set": bool(locations[name])} for name, label in SECRET_LABELS.items()],
        }

    def update_settings(self, changes: dict):
        fields(changes, TEXT_SETTINGS.keys() | {"privacy", "cameras", "babble", "volume", "quiet_hours", "brains", "alerts"})
        with settings_lock():
            before = self.settings()
            env = {}
            kinds = {}
            if "alerts" in changes:
                options = fields(changes["alerts"], ("kinds",))
                kinds = {key: boolean(value) for key, value in fields(options.get("kinds", {}), alerts.KINDS).items()}
            if "brains" in changes:
                brains = fields(changes["brains"], ("mind", "voice", "voice_name"))
                if "mind" in brains:
                    if brains["mind"] is not None and brains["mind"] not in MIND_BRAINS:
                        raise PanelError("invalid", "Choose a mind from the list.")
                    env["OPTICNERVE_MIND"] = brains["mind"] or ""
                provider = brains.get("voice", before["brains"]["voice"])
                if provider not in REALTIME_PROVIDERS:
                    raise PanelError("invalid", "Choose a voice provider from the list.")
                if "voice" in brains:
                    env["OPTICNERVE_REALTIME_PROVIDER"] = provider
                voice = brains.get("voice_name", before["brains"]["voice_name"])
                voice = short_text(voice).strip() if voice is not None else ""
                if provider == "elevenlabs" and voice and not ELEVENLABS_VOICE_ID_RE.fullmatch(voice):
                    raise PanelError("invalid", "Enter the 20-character ElevenLabs voice ID.")
                if "voice_name" in brains:
                    env["OPTICNERVE_REALTIME_VOICE"] = voice
            for key, validate in TEXT_SETTINGS.items():
                if key in changes:
                    env[f"OPTICNERVE_{key.upper()}"] = validate(short_text(changes[key]))
            if "volume" in changes:
                volume = changes["volume"]
                if type(volume) is not int or not 5 <= volume <= 100:
                    raise PanelError("invalid", "Volume must be an integer from 5 to 100.")
                env["OPTICNERVE_SPEAKER_VOLUME"] = str(volume)
            if "babble" in changes:
                env["OPTICNERVE_SPEECH"] = "babble" if boolean(changes["babble"]) else "voice"
            if "quiet_hours" in changes:
                hours = changes["quiet_hours"]
                hours = "" if hours is None else short_text(hours)
                quiet_hours_value(hours, "Quiet hours")
                env["OPTICNERVE_QUIET_HOURS"] = hours
            if "privacy" in changes:
                privacy = changes["privacy"]
                if not isinstance(privacy, dict) or privacy.keys() - set(PRIVACY):
                    raise PanelError("invalid", "Choose panorama, keep_sounds or share_images.")
                for key, value in privacy.items():
                    env[f"OPTICNERVE_{key.upper()}"] = str(boolean(value)).lower()
            rooms = {}
            if "cameras" in changes:
                cameras = changes["cameras"]
                allowed = {row["name"]: row for row in before["cameras"]}
                if not isinstance(cameras, list):
                    raise PanelError("invalid", "Give a list of cameras and rooms.")
                for row in cameras:
                    if (
                        not isinstance(row, dict)
                        or row.keys() - {"name", "model", "room"}
                        or not isinstance(row.get("name"), str)
                    ):
                        raise PanelError("invalid", "Identify a camera by name and give its room.")
                    name = row["name"]
                    if name not in allowed or ("model" in row and row["model"] != allowed[name]["model"]) or name in rooms:
                        raise PanelError("invalid", "Only the room of an existing camera can change.")
                    rooms[name] = camera_room(name, {"room": row.get("room")}, self.config.place)
            if ENV_CAMERA in rooms:
                env["OPTICNERVE_ROOM"] = rooms.pop(ENV_CAMERA)
            path = paths.cameras_file()
            original = path.read_bytes() if rooms else None
            env_path = paths.env_file()
            previous_env = env_path.read_bytes() if kinds and env and env_path.exists() else None
            if rooms:
                profiles = json.loads(original)
                for name, room in rooms.items():
                    profiles[name]["room"] = room
                write_atomic(path, (json.dumps(profiles, indent=2, ensure_ascii=False) + "\n").encode())
            env_written = False
            try:
                if env:
                    update_env_file(env_path, env)
                    env_written = True
                if kinds:
                    alerts.set_kinds(self.config.place, kinds)
            except Exception:
                if env_written:
                    restore_file(env_path, previous_env)
                if original is not None:
                    write_atomic(path, original)
                raise
            after = self.settings()
        return {**after, "restart": any(before[k] != after[k] for k in changes if k != "alerts")}
