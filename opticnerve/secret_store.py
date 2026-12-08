"""Where the bridge keeps its passwords and API keys.

OPTICNERVE_SECRET_STORE in the bridge home .env picks one of two stores:

  file     (default) the values sit in that .env, and a camera profile names a
           password_file. Plain text, private to this user (0600 on POSIX).
  keyring  the operating system's own store: Windows Credential Manager, the macOS
           Keychain, or the Secret Service / KWallet of a Linux desktop. It is tied to
           this user on this computer, so a copy of the bridge home holds no secret.
           A machine without one (a headless Linux box) uses the file store.

A variable set in the process environment wins over either store, as for every other
setting. Nothing here falls back from one store to the other.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import paths
from .envfile import read_env_file, remove_env_keys, update_env_file
from .errors import ConfigError
from .files import write_atomic
from .launcher import cli_name
from .proc import uv_sync_hint

STORE_ENV = "OPTICNERVE_SECRET_STORE"
STORES = ("file", "keyring")
CAMERA_PASSWORD = "OPTICNERVE_CAMERA_PASSWORD"
# Every secret the bridge reads by name. A camera profile's own Camera Account password is
# CAMERA_PASSWORD plus the profile (profile_secret_name).
SECRET_NAMES = (
    CAMERA_PASSWORD,
    "OPTICNERVE_CLOUD_PASSWORD",
    "ELEVENLABS_API_KEY",
    "OPENAI_API_KEY",
    "DEEPGRAM_API_KEY",
    "GEMINI_API_KEY",
    "XAI_API_KEY",
    "PICOVOICE_ACCESS_KEY",
    "AURVEK_DEVICE_TOKEN",
    "OPTICNERVE_MIND_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    # Not the owner's PIN itself: its salted hash, written only by 'opticnerve pin set' and read when it is
    # needed (pin.py), never by Config.
    "OPTICNERVE_OWNER_PIN",
)
KEYRING_EXTRA = "keyring"
# Entries are kept per bridge home, so a second home (--home, a test) never sees another's passwords.
KEYRING_SERVICE = "opticnerve"
# Backends of the keyring package that keep nothing, or refuse everything.
PLACEHOLDER_BACKENDS = ("keyring.backends.fail", "keyring.backends.null")


def read_secret_file(path: Path, what: str) -> str:
    """One password or token from a small text file a human wrote, without surrounding whitespace.

    The file must be UTF-8 (with or without a BOM). Windows PowerShell 5.1 writes UTF-16
    with '>' and a UTF-8 BOM with Out-File: decoding those as plain UTF-8 would fail or
    silently put an invisible character into the secret.
    """
    if not path.is_file():
        raise ConfigError(f"{what} does not exist: {path}")
    data = path.read_bytes()
    not_utf8 = ConfigError(
        f"{what} must be saved as UTF-8 text (for example with Notepad, or PowerShell's Set-Content -Encoding utf8): {path}"
    )
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise not_utf8
    try:
        secret = data.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise not_utf8 from exc
    if "\x00" in secret:
        raise not_utf8
    if not secret:
        raise ConfigError(f"{what} is empty: {path}")
    return secret


def selected_store() -> str:
    raw = os.environ.get(STORE_ENV)
    if raw is None:
        raw = read_env_file(paths.env_file()).get(STORE_ENV, "")
    value = raw.strip().lower() or "file"
    if value not in STORES:
        raise ConfigError(f"{STORE_ENV} must be one of: {', '.join(STORES)}; got {raw!r}")
    return value


def profile_secret_name(profile: str) -> str:
    """The keyring entry of one camera profile's Camera Account password."""
    return f"{CAMERA_PASSWORD}:{profile}"


def require_known(name: str) -> None:
    if name not in SECRET_NAMES:
        raise ConfigError(f"Unknown secret {name!r}. The bridge keeps: {', '.join(SECRET_NAMES)}")


# --- Keyring ---------------------------------------------------------------------------------


def _is_system_backend(backend: Any) -> bool:
    """True for a store the operating system protects: not a placeholder, not a third-party plain file."""
    module = type(backend).__module__
    if module == "keyring.backends.chainer":
        members = list(backend.backends)
        return bool(members) and all(_is_system_backend(member) for member in members)
    return module.startswith("keyring.backends.") and module not in PLACEHOLDER_BACKENDS


def system_keyring() -> Any:
    """The keyring module, once a store of the operating system answers behind it."""
    try:
        import keyring
        import keyring.errors
    except ImportError as exc:
        raise ConfigError(f"The keyring secret store needs the keyring extra. {uv_sync_hint(KEYRING_EXTRA)}") from exc
    backend = keyring.get_keyring()
    if not _is_system_backend(backend):
        raise ConfigError(
            f"No operating-system keyring answers on this computer (the keyring package found {type(backend).__module__}). "
            f"Set {STORE_ENV}=file in {paths.env_file()} and save the passwords again with: {cli_name()} setup"
        )
    return keyring


class Keyring:
    """This bridge home's entries in the operating system's keyring."""

    def __init__(self) -> None:
        self._keyring = system_keyring()
        self.service = f"{KEYRING_SERVICE}:{paths.home()}"

    def get(self, name: str) -> str:
        try:
            value = self._keyring.get_password(self.service, name)
        except self._keyring.errors.KeyringError as exc:
            raise RuntimeError(f"The operating system's keyring did not give {name}: {exc}") from exc
        return value or ""

    def put(self, name: str, value: str) -> None:
        try:
            self._keyring.set_password(self.service, name, value)
        except self._keyring.errors.KeyringError as exc:
            raise RuntimeError(f"The operating system's keyring did not take {name}: {exc}") from exc
        # Whoever calls this deletes the plain copy next, so the entry is read back first.
        if self.get(name) != value:
            raise RuntimeError(f"The operating system's keyring did not keep {name} as it was given")

    def delete(self, name: str) -> bool:
        """False when there was no such entry."""
        try:
            self._keyring.delete_password(self.service, name)
        except self._keyring.errors.PasswordDeleteError:
            return False
        except self._keyring.errors.KeyringError as exc:
            raise RuntimeError(f"The operating system's keyring did not delete {name}: {exc}") from exc
        return True


# --- One secret ------------------------------------------------------------------------------


def reader() -> Callable[[str], str]:
    """How Config.load looks one secret up by name ('' when it is not set). Call it once the .env is loaded."""
    if selected_store() == "file":
        return lambda name: os.getenv(name, "")
    written = [name for name, value in read_env_file(paths.env_file()).items() if name in SECRET_NAMES and value]
    if written:
        raise ConfigError(
            f"{', '.join(written)} in {paths.env_file()}: with {STORE_ENV}=keyring secrets live in the operating "
            f"system's keyring, not in that file. Move them there: {cli_name()} secrets move --to keyring"
        )
    opened: List[Keyring] = []

    def read(name: str) -> str:
        from_environment = os.environ.get(name, "")
        if from_environment:
            return from_environment
        if not opened:
            opened.append(Keyring())
        return opened[0].get(name)

    return read


def _file_store_has_no_profile_entry(name: str) -> ConfigError:
    profile = name.partition(":")[2]
    return ConfigError(
        f"The file store keeps the password of camera profile '{profile}' in the file its password_file names in "
        f"{paths.cameras_file()}: write that file (UTF-8), or use the keyring store ({STORE_ENV}=keyring)."
    )


def stored(name: str, store: Optional[str] = None) -> str:
    """What the store holds for ``name`` ('' when nothing); the process environment is not consulted."""
    if (store or selected_store()) == "keyring":
        return Keyring().get(name)
    return "" if ":" in name else read_env_file(paths.env_file()).get(name, "")


def save(name: str, value: str, store: Optional[str] = None) -> None:
    if not value:
        raise ConfigError(f"{name} cannot be empty")
    if (store or selected_store()) == "keyring":
        Keyring().put(name, value)
        return
    if ":" in name:
        raise _file_store_has_no_profile_entry(name)
    update_env_file(paths.env_file(), {name: value})


def forget(name: str, store: Optional[str] = None) -> bool:
    """Remove ``name`` from the store; False when it was not there."""
    if (store or selected_store()) == "keyring":
        return Keyring().delete(name)
    if ":" in name:
        raise _file_store_has_no_profile_entry(name)
    return bool(remove_env_keys(paths.env_file(), [name]))


# --- Every secret ----------------------------------------------------------------------------


def _read_cameras() -> Dict[str, Any]:
    path = paths.cameras_file()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Camera profile file must be a JSON object: {path}")
    return raw


def _write_cameras(raw: Dict[str, Any]) -> None:
    write_atomic(paths.cameras_file(), (json.dumps(raw, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _profiles(cameras: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {name: profile for name, profile in cameras.items() if not name.startswith("_") and isinstance(profile, dict)}


def locations() -> Dict[str, Any]:
    """Where each secret of this bridge home is set, never its value."""
    store = selected_store()
    in_file = {name for name, value in read_env_file(paths.env_file()).items() if value}
    keyring = Keyring() if store == "keyring" else None

    def where(name: str) -> str:
        if name in in_file:
            return ".env"
        if os.environ.get(name):
            return "environment"
        return "keyring" if keyring is not None and keyring.get(name) else ""

    def profile_where(name: str, profile: Dict[str, Any]) -> str:
        if profile.get("password_file"):
            return f"password_file {profile['password_file']}"
        if keyring is not None and keyring.get(profile_secret_name(name)):
            return "keyring"
        return f"the same as {CAMERA_PASSWORD}"

    report: Dict[str, Any] = {"store": store, "secrets": {name: where(name) for name in SECRET_NAMES}}
    if keyring is not None:
        report["keyring_service"] = keyring.service
    profiles = _profiles(_read_cameras())
    if profiles:
        report["camera_profiles"] = {name: profile_where(name, profile) for name, profile in profiles.items()}
    return report


def _move_to_keyring() -> Dict[str, Any]:
    keyring = Keyring()
    env_path = paths.env_file()
    in_file = {name: value for name, value in read_env_file(env_path).items() if name in SECRET_NAMES and value}
    for name, value in in_file.items():
        keyring.put(name, value)
    moved = list(in_file)
    cameras = _read_cameras()
    password_files: List[Path] = []
    for name, profile in _profiles(cameras).items():
        if not profile.get("password_file"):
            continue
        path = paths.resolve_home_path(str(profile.pop("password_file")))
        keyring.put(profile_secret_name(name), read_secret_file(path, f"The password_file of camera profile '{name}'"))
        moved.append(profile_secret_name(name))
        if path not in password_files:
            password_files.append(path)
    # The keyring holds every value (each one read back) before any plain copy goes.
    remove_env_keys(env_path, SECRET_NAMES)
    update_env_file(env_path, {STORE_ENV: "keyring"})
    if password_files:
        _write_cameras(cameras)
    for path in password_files:
        path.unlink()
    return {"store": "keyring", "moved": moved, "deleted_files": [str(path) for path in password_files]}


def _move_to_file() -> Dict[str, Any]:
    keyring = Keyring()
    values = {name: keyring.get(name) for name in SECRET_NAMES}
    values = {name: value for name, value in values.items() if value}
    moved = list(values)
    cameras = _read_cameras()
    profiles = _profiles(cameras)
    own = {name: keyring.get(profile_secret_name(name)) for name in profiles}
    own = {name: value for name, value in own.items() if value}
    moved.extend(profile_secret_name(name) for name in own)
    # A profile that already names a password_file reads that file: its keyring entry was not in use.
    to_write = {name: value for name, value in own.items() if not profiles[name].get("password_file")}
    for name in to_write:
        # The name becomes a file name. Checked for all of them before anything is written.
        if not paths.CAMERA_NAME.match(name):
            raise ConfigError(f"Camera profile names are letters, digits, '-' and '_' (up to 64): {name!r}")
    written: List[Path] = []
    for name, value in to_write.items():
        target = paths.home() / f"{name}.pass.txt"
        write_atomic(target, value.encode("utf-8"))
        profiles[name]["password_file"] = target.name
        written.append(target)
    update_env_file(paths.env_file(), {**values, STORE_ENV: "file"})
    if written:
        _write_cameras(cameras)
    # The files hold every value before the keyring lets go of them.
    for name in moved:
        keyring.delete(name)
    return {"store": "file", "moved": moved, "written_files": [str(path) for path in written]}


def move(target: str) -> Dict[str, Any]:
    """Put every secret of this bridge home into ``target`` and take it out of the other store."""
    if target not in STORES:
        raise ConfigError(f"The secret store is one of: {', '.join(STORES)}; got {target!r}")
    return _move_to_keyring() if target == "keyring" else _move_to_file()
