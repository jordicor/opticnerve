"""go2rtc lifecycle: install the pinned release, run it in the background and inspect it.

go2rtc carries the camera speakers (two-way audio) and shares each camera's sub-stream
between local readers. One go2rtc serves every camera of the bridge home at once
(speaker.relay_cameras); add a camera profile, then restart it. The bridge pins one release and
the SHA-256 of each of its assets, installs the build for this platform into
``<home>/bin`` and runs it detached, with its pid file and log in the runtime folder,
so the same commands work on Windows, macOS and Linux without shell scripts.

The pid file also stores the process start time: a pid reused by an unrelated
process after a reboot is recognized as stale and never killed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from . import paths
from .config import Config, is_loopback_url
from .errors import ConfigError
from .launcher import cli_name
from .proc import require_real_executable, run_capture
from .secret_store import SECRET_NAMES
from .security import mask_secret
from .speaker import go2rtc_config_path, go2rtc_status, relay_cameras, write_go2rtc_config

# A hand-written tapo:// source carries the TP-Link account password inside it.
OPTICNERVE_URL_ENV = "OPTICNERVE_GO2RTC_TAPO_URL"

GO2RTC_VERSION = "1.9.15"
RELEASES_URL = "https://github.com/AlexxIT/go2rtc/releases"
DOWNLOAD_URL = RELEASES_URL + "/download/v{version}/{asset}"
# The API port of the config written by speaker.write_go2rtc_config.
GO2RTC_API_PORT = 1984

# SHA-256 of the v1.9.15 release assets, from the GitHub API (assets[].digest).
ASSET_SHA256: Dict[str, str] = {
    "go2rtc_freebsd_amd64.zip": "9d7fd00fdfd2dd234508e37bb94dc9ceb3661fc90649e3e9f84bf2d123c84726",
    "go2rtc_freebsd_arm64.zip": "e5d6390625df97decedfc6dc9af9f08c241627a4e60ed280480a0b0093d6ac18",
    "go2rtc_linux_amd64": "20b46c6910734cb05ecefb234066f36868ff19b42ba1418a7a32e13a3e035712",
    "go2rtc_linux_arm": "cbffe4075a004e2015fd9d7e324800ab7968b52f49e9ce803361879d5e246028",
    "go2rtc_linux_arm64": "af416f22b21a24ab83b8d78642190b4932ae695b4e386853f11d1b0319781763",
    "go2rtc_linux_armv6": "7dc73f47548fbe472fb6e90b01abe6c1eb50e0073b22bfc4bcf34feaabc6c88d",
    "go2rtc_linux_i386": "3a4d74b7d6ba2a04c5c7e7c7ee6208f9060fd17dfcce5a0975d44b6621a85c1e",
    "go2rtc_mac_amd64.zip": "7ca6075421b824eebe0383d20bd42a6f6a7ec7591a60931d42290f1d375169b9",
    "go2rtc_mac_arm64.zip": "d0cf858a71803dce2377423bc830639137ee96c335f88e9912e7f7898374266d",
    "go2rtc_win32.zip": "98f639d9b3c1bf36242e5c745d87fb6875dfbe8c78bb3d7086c77445e486896b",
    "go2rtc_win64.zip": "5b448fc90f15c925406d8da0984301985e385050222c1c2bbdf0a76fe4b1e9cb",
    "go2rtc_win_arm64.zip": "fc5f7397d740899fb1d5f865821eb8c88b3e3951175ce60dde2dce4d1b858c7c",
}
# (platform.system(), platform.machine().lower()) -> release asset.
PLATFORM_ASSETS: Dict[Tuple[str, str], str] = {
    ("Windows", "amd64"): "go2rtc_win64.zip",
    ("Windows", "arm64"): "go2rtc_win_arm64.zip",
    ("Windows", "x86"): "go2rtc_win32.zip",
    ("Darwin", "arm64"): "go2rtc_mac_arm64.zip",
    ("Darwin", "x86_64"): "go2rtc_mac_amd64.zip",
    ("Linux", "x86_64"): "go2rtc_linux_amd64",
    ("Linux", "amd64"): "go2rtc_linux_amd64",
    ("Linux", "aarch64"): "go2rtc_linux_arm64",
    ("Linux", "arm64"): "go2rtc_linux_arm64",
    ("Linux", "armv7l"): "go2rtc_linux_arm",
    ("Linux", "armv6l"): "go2rtc_linux_armv6",
    ("Linux", "i386"): "go2rtc_linux_i386",
    ("Linux", "i686"): "go2rtc_linux_i386",
    ("FreeBSD", "amd64"): "go2rtc_freebsd_amd64.zip",
    ("FreeBSD", "arm64"): "go2rtc_freebsd_arm64.zip",
}
BINARY_NAMES = ("go2rtc", "go2rtc.exe")

DOWNLOAD_TIMEOUT = (10, 60)
DOWNLOAD_CHUNK_BYTES = 1 << 16
VERSION_TIMEOUT_SECONDS = 15
API_PROBE_TIMEOUT_SECONDS = 1.0
STARTUP_POLL_SECONDS = 0.2
STOP_POLL_SECONDS = 0.1
TERMINATE_GRACE_SECONDS = 3.0
KILL_WAIT_SECONDS = 2.0
STARTUP_LOG_LINES = 20

# Windows process access rights and wait result.
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
WAIT_TIMEOUT = 0x102


@dataclass(frozen=True)
class PidRecord:
    pid: int
    start: str


# --- Binary --------------------------------------------------------------------------------


def platform_asset(system: Optional[str] = None, machine: Optional[str] = None) -> str:
    selected_system = system or platform.system()
    selected_machine = (machine or platform.machine()).lower()
    asset = PLATFORM_ASSETS.get((selected_system, selected_machine))
    if asset is None:
        raise ConfigError(
            f"No pinned go2rtc {GO2RTC_VERSION} build for {selected_system}/{selected_machine}. "
            f"Download one from {RELEASES_URL} and set OPTICNERVE_GO2RTC_BIN to its path."
        )
    return asset


def asset_url(asset: str) -> str:
    return DOWNLOAD_URL.format(version=GO2RTC_VERSION, asset=asset)


def installed_binary_path() -> Path:
    return paths.home() / "bin" / ("go2rtc.exe" if os.name == "nt" else "go2rtc")


def binary_path(config: Config) -> Path:
    """The go2rtc the bridge runs: OPTICNERVE_GO2RTC_BIN when set, else the one 'go2rtc install' placed."""
    if config.go2rtc_bin:
        path = paths.resolve_home_path(config.go2rtc_bin)
        if not path.is_file():
            raise ConfigError(f"OPTICNERVE_GO2RTC_BIN does not exist: {path}")
        return path
    path = installed_binary_path()
    if not path.is_file():
        raise ConfigError(f"go2rtc is not installed ({path} is missing). Run: {cli_name()} go2rtc install")
    return path


def binary_version(binary: Path) -> str:
    return run_capture([str(binary), "-version"], timeout=VERSION_TIMEOUT_SECONDS).strip()


def is_pinned_version(version_output: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(GO2RTC_VERSION)}(?![\d.])", version_output) is not None


def download_asset(asset: str, dest: Path) -> str:
    """Stream a release asset into dest and verify its pinned SHA-256; returns the digest."""
    expected = ASSET_SHA256[asset]
    url = asset_url(asset)
    digest = hashlib.sha256()
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
            if response.status_code >= 400:
                raise RuntimeError(f"go2rtc download failed with HTTP {response.status_code}: {url}")
            with dest.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                    handle.write(chunk)
                    digest.update(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {asset}: expected {expected}, got {actual}. The download was deleted.")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return actual


def extract_binary(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        members = [info for info in bundle.infolist() if not info.is_dir() and PurePosixPath(info.filename).name in BINARY_NAMES]
        if len(members) != 1:
            found = ", ".join(info.filename for info in members) or "none"
            raise RuntimeError(f"Expected exactly one go2rtc binary in {archive.name}, found: {found}")
        with bundle.open(members[0]) as source, dest.open("wb") as target:
            shutil.copyfileobj(source, target)


def _pinned_version_output(binary: Path) -> Optional[str]:
    """The binary's version line when it is the pinned release; None for any other or broken binary."""
    try:
        output = binary_version(binary)
    except (OSError, RuntimeError):
        # A broken or foreign binary at the install path is simply replaced.
        return None
    return output if is_pinned_version(output) else None


def install(config: Config, force: bool = False) -> Dict[str, Any]:
    if config.go2rtc_bin:
        raise ConfigError(
            f"OPTICNERVE_GO2RTC_BIN is set ({config.go2rtc_bin}), so the bridge runs that binary and does not install "
            f"its own. Remove OPTICNERVE_GO2RTC_BIN to install the pinned go2rtc {GO2RTC_VERSION}."
        )
    asset = platform_asset()
    target = installed_binary_path()
    current = None if force or not target.is_file() else _pinned_version_output(target)
    if current is not None:
        return {
            "installed": False,
            "binary": str(target),
            "version": current,
            "message": "already installed; use --force to reinstall",
        }
    record = running_record()
    if record is not None:
        raise RuntimeError(f"go2rtc is running (pid {record.pid}). Stop it first: {cli_name()} go2rtc stop")

    target.parent.mkdir(parents=True, exist_ok=True)
    download = paths.runtime_dir() / f"{asset}.download"
    # The new binary is verified under a staging name, then swapped in atomically.
    staging = target.with_name(f"{target.stem}.staging{target.suffix}")
    try:
        digest = download_asset(asset, download)
        if asset.endswith(".zip"):
            extract_binary(download, staging)
        else:
            os.replace(download, staging)
        if os.name == "posix":
            staging.chmod(0o755)
        version = binary_version(staging)
        if not is_pinned_version(version):
            raise RuntimeError(f"Downloaded go2rtc reports {version!r}, expected version {GO2RTC_VERSION}")
        try:
            os.replace(staging, target)
        except PermissionError as exc:
            raise RuntimeError(f"Could not replace {target}; is another go2rtc using it? ({exc})") from exc
    finally:
        download.unlink(missing_ok=True)
        staging.unlink(missing_ok=True)
    return {"installed": True, "binary": str(target), "version": version, "asset": asset, "sha256": digest}


# --- Process tracking ------------------------------------------------------------------------


def pid_file() -> Path:
    return paths.runtime_dir() / "go2rtc.pid"


def log_file() -> Path:
    return paths.runtime_dir() / "go2rtc.log"


def read_pid_record() -> Optional[PidRecord]:
    path = pid_file()
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PidRecord(pid=int(raw["pid"]), start=str(raw["start"]))
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Unreadable go2rtc pid file {path}; delete it and retry") from exc


def write_pid_record(record: PidRecord) -> None:
    pid_file().write_text(json.dumps({"pid": record.pid, "start": record.start}), encoding="utf-8")


@lru_cache(maxsize=None)
def _kernel32() -> Any:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _windows_start_marker(pid: int) -> Optional[str]:
    import ctypes
    from ctypes import wintypes

    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
    if not handle:
        # No such process, or one this user cannot inspect, which is never a go2rtc we started.
        return None
    try:
        if kernel32.WaitForSingleObject(handle, 0) != WAIT_TIMEOUT:
            return None
        created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel_time), ctypes.byref(user_time)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
    finally:
        kernel32.CloseHandle(handle)


def _linux_start_marker(pid: int) -> Optional[str]:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    # Fields after the parenthesized command name (which may contain spaces): state is field 3, starttime field 22.
    fields = stat.rsplit(")", 1)[1].split()
    if fields[0] in {"Z", "X"}:
        return None
    return fields[19]


def _ps_start_marker(pid: int) -> Optional[str]:
    completed = subprocess.run(
        ["ps", "-o", "stat=", "-o", "lstart=", "-p", str(pid)],
        capture_output=True,
        text=True,
        timeout=5,
        env={**os.environ, "LC_ALL": "C"},
    )
    parts = completed.stdout.strip().split(None, 1)
    if completed.returncode != 0 or len(parts) != 2 or parts[0].startswith("Z"):
        return None
    return parts[1]


def process_start_marker(pid: int) -> Optional[str]:
    """Opaque start time of a running process, or None when no such process runs (zombies count as gone)."""
    if os.name == "nt":
        return _windows_start_marker(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # It exists but belongs to another user; its start time still tells it apart.
    if sys.platform.startswith("linux"):
        return _linux_start_marker(pid)
    return _ps_start_marker(pid)


def is_same_process(record: PidRecord) -> bool:
    return process_start_marker(record.pid) == record.start


def running_record() -> Optional[PidRecord]:
    """The recorded go2rtc process when it is still the one 'go2rtc start' launched."""
    record = read_pid_record()
    if record is None or not is_same_process(record):
        return None
    return record


def _wait_until_gone(record: PidRecord, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while is_same_process(record):
        if time.monotonic() >= deadline:
            return False
        time.sleep(STOP_POLL_SECONDS)
    return True


def _terminate(record: PidRecord) -> None:
    try:
        os.kill(record.pid, signal.SIGTERM)  # On Windows this is TerminateProcess.
    except ProcessLookupError:
        return
    if _wait_until_gone(record, TERMINATE_GRACE_SECONDS):
        return
    if os.name == "nt":
        raise RuntimeError(f"go2rtc pid {record.pid} did not exit after TerminateProcess")
    os.kill(record.pid, signal.SIGKILL)
    if not _wait_until_gone(record, KILL_WAIT_SECONDS):
        raise RuntimeError(f"go2rtc pid {record.pid} did not exit after SIGKILL")


# --- Lifecycle -------------------------------------------------------------------------------


def require_local_api_url(config: Config) -> None:
    """'go2rtc start' runs go2rtc on this machine, so OPTICNERVE_GO2RTC_URL must point at the generated API listener."""
    url = config.go2rtc_url
    if urlparse(url).port != GO2RTC_API_PORT or not (config.go2rtc_lan or is_loopback_url(url)):
        raise ConfigError(
            f"OPTICNERVE_GO2RTC_URL is {url}, but 'go2rtc start' runs go2rtc on this machine with its API on port "
            f"{GO2RTC_API_PORT}. Set OPTICNERVE_GO2RTC_URL=http://127.0.0.1:{GO2RTC_API_PORT}, or run your own go2rtc instead."
        )


def api_answers(config: Config) -> bool:
    try:
        requests.get(f"{config.go2rtc_url}/api", timeout=API_PROBE_TIMEOUT_SECONDS)
    except (requests.ConnectionError, requests.Timeout):
        return False
    return True


def launch_command(config: Config, config_path: Path) -> List[str]:
    return [str(binary_path(config)), "-c", str(config_path)]


def child_environment(references: Dict[str, str]) -> Dict[str, str]:
    """go2rtc's environment: this process's without the secrets the bridge loaded (go2rtc and the
    ffmpeg it runs need none of them), plus the values its config file refers to."""
    hidden = {*SECRET_NAMES, OPTICNERVE_URL_ENV}
    return {**{name: value for name, value in os.environ.items() if name not in hidden}, **references}


def _spawn_detached(command: List[str], log_path: Path, environment: Dict[str, str]) -> subprocess.Popen:
    options: Dict[str, Any] = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True
    with log_path.open("wb") as log:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=str(log_path.parent),
            env=environment,
            **options,
        )


def _stop_child(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=KILL_WAIT_SECONDS)


def log_tail(path: Path, lines: int) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        tail = deque(handle, maxlen=lines)
    return mask_secret("".join(tail)).rstrip("\n")


def start(
    config: Config,
    mode: str = "auto",
    tapo_auth: Optional[str] = None,
    wait_seconds: float = 10.0,
) -> Dict[str, Any]:
    if wait_seconds <= 0:
        raise ConfigError("wait_seconds must be greater than 0")
    require_real_executable("ffmpeg")  # go2rtc runs ffmpeg for the speaker and stops it to cut a sound short
    command = launch_command(config, go2rtc_config_path())
    require_local_api_url(config)
    cameras = relay_cameras()
    record = read_pid_record()
    if record is not None:
        if is_same_process(record):
            raise RuntimeError(f"go2rtc is already running (pid {record.pid}). Stop it first: {cli_name()} go2rtc stop")
        pid_file().unlink()
    if api_answers(config):
        raise RuntimeError(
            f"Something already answers at {config.go2rtc_url}/api (another go2rtc?). Stop it before 'go2rtc start'."
        )
    setup = write_go2rtc_config(config, mode, tapo_auth, cameras)

    log_path = log_file()
    process = _spawn_detached(command, log_path, child_environment(setup.environment))
    # Recorded before waiting, so 'go2rtc stop' can still find it if this command is interrupted.
    marker = process_start_marker(process.pid)
    if marker is not None:
        write_pid_record(PidRecord(process.pid, marker))
    deadline = time.monotonic() + wait_seconds
    while True:
        code = process.poll()
        if code is not None:
            pid_file().unlink(missing_ok=True)
            raise RuntimeError(
                f"go2rtc exited with code {code} while starting. Last log lines:\n{log_tail(log_path, STARTUP_LOG_LINES)}"
            )
        if api_answers(config):
            break
        if time.monotonic() >= deadline:
            _stop_child(process)
            pid_file().unlink(missing_ok=True)
            raise RuntimeError(
                f"go2rtc did not answer at {config.go2rtc_url}/api within {wait_seconds:g}s and was stopped. "
                f"Last log lines:\n{log_tail(log_path, STARTUP_LOG_LINES)}"
            )
        time.sleep(STARTUP_POLL_SECONDS)
    return {
        "started": True,
        "pid": process.pid,
        "binary": command[0],
        "mode": mode,
        "config": str(setup.path),
        "log": str(log_path),
        "url": config.go2rtc_url,
    }


def stop(config: Config) -> Dict[str, Any]:
    record = read_pid_record()
    if record is None:
        return {"stopped": False, "running": False, "message": "go2rtc is not running (no pid file)"}
    if not is_same_process(record):
        pid_file().unlink()
        return {
            "stopped": False,
            "running": False,
            "pid": record.pid,
            "message": f"go2rtc pid {record.pid} was no longer running; removed the stale pid file",
        }
    _terminate(record)
    pid_file().unlink()
    return {"stopped": True, "running": False, "pid": record.pid}


def stream_summary(streams: Dict[str, Any]) -> Dict[str, List[str]]:
    """Stream name -> masked producer URLs, from go2rtc's /api/streams."""
    return {
        name: [mask_secret(str(producer.get("url", ""))) for producer in (info or {}).get("producers") or []]
        for name, info in streams.items()
    }


@lru_cache(maxsize=4)
def _installed_version(binary: Path, mtime_ns: int, size: int) -> str:
    """Polling the panel starts the version process once per installed binary revision."""
    return binary_version(binary)


def local_status(config: Config) -> Dict[str, Any]:
    """Read the installation and managed process without opening the streams API."""
    report: Dict[str, Any] = {"binary": None, "version": None}
    try:
        binary = binary_path(config)
    except ConfigError as exc:
        report["binary_error"] = str(exc)
    else:
        report["binary"] = str(binary)
        stat = binary.stat()
        report["version"] = _installed_version(binary, stat.st_mtime_ns, stat.st_size)
    record = read_pid_record()
    report["pid"] = record.pid if record else None
    report["running"] = record is not None and is_same_process(record)
    return report


def status(config: Config) -> Dict[str, Any]:
    report = local_status(config)
    report["url"] = config.go2rtc_url
    report["api"] = api_answers(config)
    report["streams"] = stream_summary(go2rtc_status(config)) if report["api"] else None
    report["log"] = str(log_file())
    return report


def logs(config: Config, lines: int = 50) -> str:
    if lines <= 0:
        raise ConfigError("--lines must be greater than 0")
    path = log_file()
    if not path.is_file():
        raise RuntimeError(f"No go2rtc log at {path} yet. Start it with: {cli_name()} go2rtc start")
    return log_tail(path, lines)
