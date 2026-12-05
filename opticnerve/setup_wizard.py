"""First-run setup: find the camera, save its credentials in the bridge home and test them.

Interactive by default: passwords are read with getpass and never echoed or printed.
AI agents use --non-interactive, with every answer as a flag and the secrets in files a
human wrote, so the agent never needs to see a password.
"""

from __future__ import annotations

import argparse
import getpass
import importlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from typing import Callable, Dict, List
from urllib.parse import urlsplit

from . import paths, secret_store
from .config import LANGUAGES, Config
from .discovery import DEFAULT_TIMEOUT_SECONDS, describe_device, discover, is_valid_host
from .doctor import STT_CLOUD_KEYS, Check, camera_live_checks, format_check, redact
from .envfile import read_env_file, update_env_file
from .errors import ConfigError
from .local_whisper import MODEL_SIZES, WhisperProfile, cached_model, cpu_compute_type, prepare_model, recommend_profile
from .personas import list_personas, load_persona
from .products import ProductProfile
from .secret_store import SECRET_NAMES, STORE_ENV, STORES, read_secret_file
from .security import mask_secret
from .stt import check_speech_connection, stt_transcribe_once

DEFAULT_LANGUAGE = "en"
DEFAULT_PERSONA = "kawaii"
MAX_PET_NAME_LENGTH = 40
SETUP_KEYS = (
    "OPTICNERVE_HOST",
    "OPTICNERVE_CAMERA_USER",
    "OPTICNERVE_CAMERA_PASSWORD",
    "OPTICNERVE_LANGUAGE",
    "OPTICNERVE_PERSONA",
    "OPTICNERVE_PET_NAME",
    "OPTICNERVE_CLOUD_PASSWORD",
    STORE_ENV,
)
GLOBAL_OVERRIDES = (("camera", "--camera"), ("persona", "--persona"), ("language", "--language"), ("speech", "--speech"))
NON_INTERACTIVE_FLAGS = (
    ("host", "--host"),
    ("user", "--user"),
    ("password_file", "--password-file"),
    ("cloud_password_file", "--cloud-password-file"),
    ("setup_language", "--language"),
    ("setup_persona", "--persona"),
    ("pet_name", "--pet-name"),
    ("secret_store", "--secret-store"),
)
STORE_CHOICES = {
    "keyring": "This computer's own password store (Windows Credential Manager, macOS Keychain, Linux desktop keyring)",
    "file": "The .env file in the bridge home (plain text, readable only by you)",
}
NEXT_STEPS = (
    ("opticnerve go2rtc install", "download go2rtc, the link to the camera speaker"),
    ("opticnerve go2rtc start", "run it in the background"),
    ("opticnerve sound hello", "your pet says hello through the camera"),
    ("opticnerve gesture yes", "and nods"),
)
ENV_HEADER = (
    '# opticnerve settings for this computer, written by "opticnerve setup".\n'
    "# Keep this file private: with OPTICNERVE_SECRET_STORE=file it holds your camera passwords.\n"
    "# All options: .env.example in the repository.\n"
)
CAMERA_ACCOUNT_HELP = """
Camera Account: lets this computer see and move the camera over your local network.
  In the Tapo app: your camera -> Settings (gear icon) -> Advanced Settings -> Camera Account.
  Create a username and password there. It is NOT your TP-Link (Tapo app) login."""
SPEAKER_HELP = """
Camera speaker (optional): Tapo's two-way audio only works through its own protocol, which is protected by
your TP-Link account (Tapo app) password. It stays on this computer and is only used to talk to the camera."""


@dataclass(frozen=True)
class SetupAnswers:
    host: str
    user: str
    password: str
    language: str
    persona: str
    pet_name: str
    cloud_password: str  # empty: leave the stored OPTICNERVE_CLOUD_PASSWORD as it is
    store: str

    def settings(self) -> Dict[str, str]:
        return {
            "OPTICNERVE_HOST": self.host,
            "OPTICNERVE_CAMERA_USER": self.user,
            "OPTICNERVE_LANGUAGE": self.language,
            "OPTICNERVE_PERSONA": self.persona,
            "OPTICNERVE_PET_NAME": self.pet_name,
        }

    def secrets(self) -> Dict[str, str]:
        secrets = {"OPTICNERVE_CAMERA_PASSWORD": self.password}
        if self.cloud_password:
            secrets["OPTICNERVE_CLOUD_PASSWORD"] = self.cloud_password
        return secrets


# --- Validation -----------------------------------------------------------------


def validate_host(value: str) -> str:
    host = value.strip()
    if not is_valid_host(host):
        raise ConfigError(f"The camera host must be a bare IP address or hostname like 192.168.1.50, got {host!r}")
    return host


def validate_user(value: str) -> str:
    user = value.strip()
    if not user:
        raise ConfigError("The Camera Account username cannot be empty")
    return user


def validate_language(value: str) -> str:
    language = value.strip().lower()
    if language not in LANGUAGES:
        raise ConfigError(f"Language must be one of: {', '.join(LANGUAGES)}; got {value!r}")
    return language


def validate_persona(value: str) -> str:
    name = value.strip().lower()
    load_persona(name)
    return name


def validate_pet_name(value: str) -> str:
    name = value.strip()
    if len(name) > MAX_PET_NAME_LENGTH:
        raise ConfigError(f"The pet name can have at most {MAX_PET_NAME_LENGTH} characters")
    return name


def validate_store(value: str) -> str:
    """A secret store that works here: the keyring one must answer before anything is saved into it."""
    store = value.strip().lower()
    if store not in STORES:
        raise ConfigError(f"The secret store is one of: {', '.join(STORES)}; got {value!r}")
    if store == "keyring":
        secret_store.Keyring()
    return store


def keyring_available() -> bool:
    try:
        secret_store.Keyring()
    except ConfigError:
        return False
    return True


def reject_global_overrides(args: argparse.Namespace) -> None:
    used = [flag for dest, flag in GLOBAL_OVERRIDES if getattr(args, dest, None) is not None]
    if used:
        raise ConfigError(
            f"setup writes the default configuration and does not take the global {', '.join(used)} option. "
            "Answer the prompts, or pass --language/--persona after 'setup' with --non-interactive."
        )


def ensure_setup_takes_effect(existing: Dict[str, str]) -> None:
    """Refuse early when the environment or a camera profile would shadow what setup writes."""
    profile = os.environ.get("OPTICNERVE_CAMERA_PROFILE", "").strip() or existing.get("OPTICNERVE_CAMERA_PROFILE", "").strip()
    if profile:
        raise ConfigError(
            f"OPTICNERVE_CAMERA_PROFILE={profile} is set, so the camera comes from {paths.cameras_file()} and setup's "
            f"answers would be ignored. Clear OPTICNERVE_CAMERA_PROFILE (environment and {paths.env_file()}) or edit that profile."
        )
    shadowed = [key for key in SETUP_KEYS if key in os.environ]
    if shadowed:
        raise ConfigError(
            f"These environment variables override {paths.env_file()}, so setup's answers would be ignored: "
            f"{', '.join(shadowed)}. Unset them and run setup again."
        )


def verify_saved(config: Config, answers: SetupAnswers) -> None:
    expected = {
        "OPTICNERVE_HOST": (config.host, answers.host),
        "OPTICNERVE_CAMERA_USER": (config.camera_user, answers.user),
        "OPTICNERVE_CAMERA_PASSWORD": (config.camera_password, answers.password),
        "OPTICNERVE_LANGUAGE": (config.language, answers.language),
        "OPTICNERVE_PERSONA": (config.persona, answers.persona),
        "OPTICNERVE_PET_NAME": (config.pet_name, answers.pet_name),
        STORE_ENV: (secret_store.selected_store(), answers.store),
    }
    if answers.cloud_password:
        expected["OPTICNERVE_CLOUD_PASSWORD"] = (config.tapo_cloud_password, answers.cloud_password)
    different = [key for key, (actual, wanted) in expected.items() if actual != wanted]
    if different:
        raise ConfigError(
            f"Saved the answers, but the reloaded configuration differs for {', '.join(different)}: "
            "something else overrides them (environment variables or a camera profile)."
        )


# --- Non-interactive ------------------------------------------------------------


def non_interactive_answers(
    args: argparse.Namespace, existing: Dict[str, str], current_store: str, product: ProductProfile | None = None
) -> SetupAnswers:
    missing = [flag for dest, flag in NON_INTERACTIVE_FLAGS[:3] if not getattr(args, dest)]
    if missing:
        raise ConfigError(
            f"setup --non-interactive needs {', '.join(missing)}. Secrets go in files a human writes outside "
            "the repository, e.g. --password-file ~/camera.pass.txt"
        )
    pet_name = args.pet_name if args.pet_name is not None else existing.get("OPTICNERVE_PET_NAME", "")
    return SetupAnswers(
        host=validate_host(args.host),
        user=validate_user(args.user),
        password=read_secret_file(paths.resolve_cwd_path(args.password_file), "--password-file file"),
        language=validate_language(args.setup_language or existing.get("OPTICNERVE_LANGUAGE") or DEFAULT_LANGUAGE),
        persona=validate_persona(
            args.setup_persona or existing.get("OPTICNERVE_PERSONA") or (product.persona if product else DEFAULT_PERSONA)
        ),
        pet_name=validate_pet_name(pet_name),
        cloud_password=(
            read_secret_file(paths.resolve_cwd_path(args.cloud_password_file), "--cloud-password-file file")
            if args.cloud_password_file
            else ""
        ),
        store=validate_store(args.secret_store or current_store),
    )


# --- Interactive ----------------------------------------------------------------


def require_terminal() -> None:
    if sys.stdin is None or not sys.stdin.isatty():
        raise ConfigError(
            "Interactive setup needs a terminal. AI agents and scripts: opticnerve setup --non-interactive "
            "--host <camera ip> --user <camera account user> --password-file <file> (see: opticnerve setup --help)"
        )


def reject_non_interactive_flags(args: argparse.Namespace) -> None:
    used = [flag for dest, flag in NON_INTERACTIVE_FLAGS if getattr(args, dest) is not None]
    if used:
        raise ConfigError(f"{', '.join(used)}: these options can only be used with --non-interactive")


def _ask(question: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{question}{suffix}: ").strip()
    except EOFError as exc:
        raise ConfigError("Setup cancelled: no more input. AI agents: use setup --non-interactive") from exc
    return answer or default


def _ask_secret(question: str) -> str:
    try:
        return getpass.getpass(f"{question}: ").strip()
    except EOFError as exc:
        raise ConfigError("Setup cancelled: no more input. AI agents: use setup --non-interactive") from exc


def _ask_choice(question: str, default: str, options: List[str], validate: Callable[[str], str]) -> str:
    """Accept a number from the printed list or a free-form value checked by ``validate``."""
    while True:
        # _ask stays outside the try: running out of input must cancel setup, not ask again.
        answer = _ask(question, default)
        if options and answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        try:
            return validate(answer)
        except ConfigError as exc:
            print(f"  {exc}")


def _ask_valid(question: str, default: str, validate: Callable[[str], str]) -> str:
    return _ask_choice(question, default, [], validate)


def _pick(question: str, choices: dict[str, str], default: str) -> str:
    names = list(choices)
    for index, description in enumerate(choices.values(), 1):
        print(f"  {index}) {description}")

    def validate(value: str) -> str:
        if value not in choices:
            raise ConfigError(f"Choose a number from 1 to {len(names)}.")
        return value

    return _ask_choice(question, str(names.index(default) + 1), names, validate)


def _ask_host(current: str) -> str:
    print(f"\nLooking for cameras on your network ({DEFAULT_TIMEOUT_SECONDS:g} s)...")
    try:
        devices = discover(DEFAULT_TIMEOUT_SECONDS)["devices"]
    except (OSError, RuntimeError) as exc:
        print(f"  Discovery did not work on this computer ({mask_secret(str(exc))}).")
        devices = []
    if devices:
        for index, device in enumerate(devices, start=1):
            print(f"  {index}) {describe_device(device)}")
        return _ask_choice("Pick a number, or type the camera IP", current or "1", [d["host"] for d in devices], validate_host)
    print("  No camera answered. Find its IP in the Tapo app: your camera -> Settings -> Device Info.")
    return _ask_valid("Camera IP address", current, validate_host)


def _ask_password(current: str) -> str:
    keep = " (Enter keeps the current one)" if current else ""
    while True:
        password = _ask_secret(f"Camera Account password{keep}") or current
        if password:
            return password
        print("  The Camera Account password cannot be empty.")


def _ask_persona(current: str) -> str:
    personas = list_personas()
    print("\nPersonas:")
    for index, item in enumerate(personas, start=1):
        print(f"  {index}) {item['name']:<8} {item['description']}")
    return _ask_choice("Persona", current, [item["name"] for item in personas], validate_persona)


def _ask_store(current_store: str, chosen_before: bool) -> str:
    """Where the passwords go. The first time, the computer's own store is offered when it answers."""
    default = current_store if chosen_before or not keyring_available() else "keyring"
    print("\nWhere should this computer keep your passwords?")
    names = list(STORE_CHOICES)
    for index, description in enumerate(STORE_CHOICES.values(), 1):
        print(f"  {index}) {description}")
    while True:
        answer = _ask("Keep them in", str(names.index(default) + 1))
        choice = names[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= len(names) else answer
        try:
            return validate_store(choice)
        except ConfigError as exc:
            print(f"  {exc}")


def interactive_answers(existing: Dict[str, str], current_store: str, product: ProductProfile | None = None) -> SetupAnswers:
    host = _ask_host(existing.get("OPTICNERVE_HOST", ""))
    print(CAMERA_ACCOUNT_HELP)
    user = _ask_valid("Camera Account username", existing.get("OPTICNERVE_CAMERA_USER", ""), validate_user)
    store = _ask_store(current_store, bool(existing.get(STORE_ENV)))
    password = _ask_password(secret_store.stored("OPTICNERVE_CAMERA_PASSWORD", current_store))
    print()
    language = _ask_valid(
        f"Language ({'/'.join(LANGUAGES)})", existing.get("OPTICNERVE_LANGUAGE") or DEFAULT_LANGUAGE, validate_language
    )
    persona = _ask_persona(existing.get("OPTICNERVE_PERSONA") or (product.persona if product else DEFAULT_PERSONA))
    current_name = existing.get("OPTICNERVE_PET_NAME", "")
    shown_name = current_name or (product.default_name if product else load_persona(persona).default_name)
    # An empty stored name uses the same product/persona default at setup and at runtime.
    pet_name = _ask_valid("Pet name", shown_name, validate_pet_name)
    if pet_name == shown_name:
        pet_name = current_name
    print(SPEAKER_HELP)
    has_cloud_password = bool(secret_store.stored("OPTICNERVE_CLOUD_PASSWORD", current_store))
    keep = "Enter keeps the current one" if has_cloud_password else "Enter to skip; you can add it later"
    cloud_password = _ask_secret(f"TP-Link account password ({keep})")
    return SetupAnswers(
        host=host,
        user=user,
        password=password,
        language=language,
        persona=persona,
        pet_name=pet_name,
        cloud_password=cloud_password,
        store=store,
    )


# --- Run ------------------------------------------------------------------------


def _ensure_hearing_software(inherited: dict[str, str]) -> None:
    if (
        all(importlib.util.find_spec(name) is not None for name in ("faster_whisper", "psutil", "av"))
        and int(importlib.metadata.version("av").split(".")[0]) < 19
    ):
        return
    uv = inherited.get("UV") or shutil.which("uv", path=inherited.get("PATH"))
    if not uv or sys.prefix == sys.base_prefix:
        raise ConfigError(
            "Local hearing needs the optional speech packages. Run 'uv sync --inexact --extra local-stt' "
            "in the checkout, then 'uv run opticnerve setup --hearing'."
        )
    print("Installing the optional local speech software in the bridge's Python environment...", flush=True)
    project = paths.PACKAGE_DIR.parent
    if (project / "uv.lock").is_file() and (project / "pyproject.toml").is_file():
        command = [uv, "sync", "--project", str(project), "--frozen", "--inexact", "--no-install-project", "--extra", "local-stt"]
    else:
        # Wheel installations have no project lockfile. Only install the dependencies of this extra.
        command = [uv, "pip", "install", "--python", sys.executable, "faster-whisper>=1.1,<2", "av<19", "psutil>=5.9,<8"]
    # The installer only needs the original process environment, not the credentials loaded from the bridge home.
    result = subprocess.run(command, env={**inherited, "UV_PROJECT_ENVIRONMENT": sys.prefix})
    if result.returncode:
        raise ConfigError("Could not install the local speech software. See the uv output above and run setup --hearing again.")
    importlib.invalidate_caches()


def _local_hearing_choice(automatic: bool, inherited: dict[str, str]) -> tuple[WhisperProfile, bool] | None:
    _ensure_hearing_software(inherited)
    profile, reason = recommend_profile()
    print(f"Recommended for this computer: Whisper {profile.model} on {profile.device.upper()} ({profile.compute_type}).")
    print(reason + ".")
    while True:
        cached = cached_model(profile.model)
        size = MODEL_SIZES[profile.model]
        download = "already downloaded" if cached else f"about {size} to download"
        print(f"Whisper {profile.model} on {profile.device.upper()} ({profile.compute_type}), {download}.")
        action = (
            "use"
            if automatic
            else _pick(
                "Local speech setup",
                {
                    "use": "Use these settings and test the included clip",
                    "change": "Change device or model",
                    "skip": "Skip for now",
                },
                "use",
            )
        )
        if action == "skip":
            return None
        if action == "use":
            return profile, cached
        device = _pick("Speech device", {"cpu": "CPU", "cuda": "NVIDIA GPU (CUDA required)"}, profile.device)
        model = _pick(
            "Multilingual Whisper model", {name: f"{name} (about {size})" for name, size in MODEL_SIZES.items()}, profile.model
        )
        precision = cpu_compute_type() if device == "cpu" else "float16"
        profile = WhisperProfile(model, device, precision)


def _server_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        _ = parsed.port  # A malformed port raises ValueError.
    except ValueError as exc:
        raise ConfigError("Enter a valid transcription server URL.") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError("Enter the full http:// or https:// transcription endpoint.")
    if parsed.path.rstrip("/") in ("", "/v1"):
        return parsed._replace(path="/v1/audio/transcriptions").geturl()
    return value


def setup_hearing(config: Config, inherited: dict[str, str], *, standalone: bool, automatic: bool = False) -> None:
    choices = {
        "keep": "Keep current settings / skip for now",
        "local": "On this computer (installs optional speech software)",
        "server": "Use a transcription server on my network",
        "cloud": "Use a cloud speech provider",
    }
    mode = "local" if automatic else _pick("Where should your pet recognize speech?", choices, "local" if standalone else "keep")
    if mode == "keep":
        return
    model_to_download = None
    if mode == "local":
        local_choice = _local_hearing_choice(automatic, inherited)
        if local_choice is None:
            return
        profile, cached = local_choice
        if not cached:
            model_to_download = profile.model
        backend = "local-whisper"
        updates = {
            "OPTICNERVE_WHISPER_MODEL": profile.model,
            "OPTICNERVE_WHISPER_DEVICE": profile.device,
            "OPTICNERVE_WHISPER_COMPUTE_TYPE": profile.compute_type,
        }
        candidate = replace(config, whisper_profile=profile)
    elif mode == "server":
        backend = "local-http"
        current_url = config.stt_url or "http://127.0.0.1:8000/v1/audio/transcriptions"
        shown_url = mask_secret(current_url)
        url = _ask_valid(
            "Transcription endpoint", shown_url, lambda value: _server_url(current_url if value == shown_url else value)
        )
        model = _ask("Model name expected by this server", config.stt_http_model)
        updates = {"OPTICNERVE_STT_URL": url, "OPTICNERVE_STT_HTTP_MODEL": model}
        candidate = replace(config, stt_url=url, stt_http_model=model)
    else:
        backend = _pick(
            "Speech provider",
            {"openai": "OpenAI API", "elevenlabs": "ElevenLabs", "deepgram": "Deepgram"},
            config.stt_backend if config.stt_backend in STT_CLOUD_KEYS else "openai",
        )
        key = STT_CLOUD_KEYS[backend]
        field = key.lower()
        token = getattr(config, field) or _ask_secret(f"{backend} API key")
        if not token:
            raise ConfigError(f"A {backend} API key is required.")
        updates = {} if getattr(config, field) else {key: token}
        candidate = replace(config, **{field: token})

    updates["OPTICNERVE_STT_BACKEND"] = backend
    shadowed = [key for key, value in updates.items() if key in inherited and inherited[key] != value]
    if shadowed:
        raise ConfigError(f"Environment variables override these settings: {', '.join(shadowed)}. Unset them before saving.")
    if model_to_download:
        prepare_model(model_to_download)
    test = "sample"
    if mode != "local":
        notice = " (the provider may charge)" if mode == "cloud" else ""
        test = _pick(
            "How should setup check this service?",
            {
                "check": "Check the connection without sending audio",
                "sample": "Send the included voice clip" + notice,
                "skip": "Skip for now",
            },
            "check",
        )
        if test == "skip":
            return
    secrets = candidate.secret_values()
    try:
        if test == "check":
            check_speech_connection(candidate, backend)
            print("Service reachable. No audio was sent.")
        else:
            sample = paths.data_file("hearing") / f"check.{config.language}.wav"
            print("Checking speech recognition with the included clip (microphone off)...", flush=True)
            text = stt_transcribe_once(candidate, backend, sample, config.language, candidate.stt_url)
            print(f"Transcript: {mask_secret(text, secrets)}")
            word = {"en": "left", "es": "izquierda"}[config.language]
            if word not in re.findall(r"\w+", text.casefold()):
                raise ConfigError(f"The transcript did not contain the direction '{word}' from the test clip.")
    except Exception as exc:
        detail = mask_secret(str(exc), secrets)
        raise RuntimeError(f"Speech recognition test failed: {detail}. Hearing settings were not saved.") from None
    new_secrets = {key: updates.pop(key) for key in list(updates) if key in SECRET_NAMES}
    update_env_file(paths.env_file(), updates, new_file_header=ENV_HEADER)
    for key, value in new_secrets.items():
        secret_store.save(key, value)
    print(f"Saved speech recognition settings ({backend}) to {paths.env_file()}.")


def test_connection(config: Config) -> List[Check]:
    return redact(camera_live_checks(config), config.secret_values())


def describe_saved(answers: SetupAnswers) -> List[str]:
    where = "the operating system's keyring" if answers.store == "keyring" else str(paths.env_file())
    lines = [f"  {key}={value}" for key, value in answers.settings().items()]
    lines.extend(f"  {key}=*** (hidden, in {where})" for key in answers.secrets())
    return lines


def save_answers(answers: SetupAnswers, current_store: str) -> None:
    """Write the settings to the .env and the passwords to the chosen store. A change of store
    takes every other secret of this bridge home along."""
    env_path = paths.env_file()
    update_env_file(env_path, answers.settings(), new_file_header=ENV_HEADER)
    if answers.store != current_store:
        moved = secret_store.move(answers.store)["moved"]
        if moved:
            print(f"Moved to the {answers.store} store: {', '.join(moved)}")
    update_env_file(env_path, {STORE_ENV: answers.store})
    for name, value in answers.secrets().items():
        secret_store.save(name, value, answers.store)


def next_steps(config: Config, command: str = "opticnerve") -> List[str]:
    lines = ["", "Next steps:"]
    width = max(len(command) for command, _ in NEXT_STEPS)
    lines.extend(f"  {step.replace('opticnerve', command, 1):<{width}}  # {purpose}" for step, purpose in NEXT_STEPS)
    if not (config.tapo_cloud_password or config.go2rtc_tapo_url):
        lines.append(
            f"The speaker needs your TP-Link account password: run setup again, or: {command} secrets set OPTICNERVE_CLOUD_PASSWORD"
        )
    lines.append(f"Configure speech recognition at any time: {command} setup --hearing")
    lines.append(f"Check everything at any time: {command} doctor --live")
    return lines


def run_setup(args: argparse.Namespace, *, product: ProductProfile | None = None) -> int:
    reject_global_overrides(args)
    inherited = dict(os.environ)
    if args.hearing:
        reject_non_interactive_flags(args)
        if not args.non_interactive:
            require_terminal()
        setup_hearing(Config.load(), inherited, standalone=True, automatic=args.non_interactive)
        return 0
    env_path = paths.env_file()
    existing = read_env_file(env_path)
    current_store = secret_store.selected_store()
    if args.non_interactive:
        answers = non_interactive_answers(args, existing, current_store, product)
        ensure_setup_takes_effect(existing)
        print(f"Bridge home: {paths.home()}")
    else:
        reject_non_interactive_flags(args)
        require_terminal()
        ensure_setup_takes_effect(existing)
        print(f"Bridge home: {paths.home()}")
        print(f"Your answers are saved in {env_path} on this computer. Passwords are typed hidden and never shown.")
        answers = interactive_answers(existing, current_store, product)

    save_answers(answers, current_store)
    print(f"\nSaved {env_path}:")
    print("\n".join(describe_saved(answers)))
    config = Config.load()
    verify_saved(config, answers)

    if args.no_test:
        print("\nSkipped the connection test (--no-test).")
    else:
        print("\nTesting the camera connection...")
        results = test_connection(config)
        width = max(len(item["id"]) for item in results)
        for item in results:
            print(format_check(item, width))
        if any(item["status"] == "fail" for item in results):
            print("\nFix the problems above, then run: opticnerve doctor --live")
            return 1
    if not args.non_interactive:
        setup_hearing(config, inherited, standalone=False)
    print("\n".join(next_steps(config, product.name if product else "opticnerve")))
    return 0
