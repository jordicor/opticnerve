"""Hardware selection and inference for Whisper on this computer."""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

from .errors import ConfigError
from .launcher import cli_name
from .proc import uv_sync_hint

# Approximate download sizes for the multilingual CTranslate2 repositories, including the tokenizer.
MODEL_SIZES = {
    "tiny": "78 MB",
    "base": "148 MB",
    "small": "486 MB",
    "medium": "1.53 GB",
    "large-v3-turbo": "1.62 GB",
    "large-v3": "3.1 GB",
}


@dataclass(frozen=True)
class WhisperProfile:
    model: str
    device: str
    compute_type: str
    cpu_threads: int = 0  # Zero uses the speech engine's normal threading settings.

    @classmethod
    def from_environment(cls) -> WhisperProfile | None:
        model = os.getenv("OPTICNERVE_WHISPER_MODEL", "").strip()
        if not model:
            return None
        device = os.getenv("OPTICNERVE_WHISPER_DEVICE", "cpu").strip()
        precision = os.getenv("OPTICNERVE_WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "float16").strip()
        return cls(model, device, precision)


def require_local_engine() -> None:
    try:
        import faster_whisper  # noqa: F401
    except ImportError as exc:
        raise ConfigError(f"Local speech recognition needs {uv_sync_hint('local-stt')}.") from exc


@cache
def register_cuda_dll_dirs() -> tuple:
    """Keep Windows DLL directory handles alive for the lifetime of the process."""
    if os.name != "nt":
        return ()
    try:
        import nvidia
    except ImportError:
        return ()
    handles = []
    for base in nvidia.__path__:
        for subdirectory in ("cublas", "cudnn", "cuda_nvrtc"):
            folder = Path(base) / subdirectory / "bin"
            if folder.is_dir():
                handles.append(os.add_dll_directory(str(folder)))
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
    return tuple(handles)


def _gpu_memory() -> tuple[int, str]:
    import ctranslate2

    register_cuda_dll_dirs()
    if not ctranslate2.get_cuda_device_count():
        return 0, "No CUDA GPU is available to the speech engine"
    if "float16" not in ctranslate2.get_supported_compute_types("cuda"):
        return 0, "The CUDA device does not support FP16 speech recognition"
    for library in ("cublas64_12.dll", "cudnn64_9.dll") if os.name == "nt" else ("libcublas.so.12", "libcudnn.so.9"):
        location = library
        if os.name == "nt":
            # Python's DLL loader does not search PATH, where the system CUDA toolkit puts its libraries.
            for directory in os.get_exec_path():
                candidate = Path(directory) / library
                if candidate.is_absolute() and candidate.is_file():
                    location = str(candidate)
                    break
        try:
            ctypes.CDLL(location)
        except OSError:
            return 0, f"The CUDA library {library} is unavailable"
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", device, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        name, memory = result.stdout.strip().rsplit(",", 1)
        free_mib = int(memory.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0, "Free GPU memory could not be determined"
    return free_mib, f"{name.strip()} has {free_mib / 1024:.1f} GiB of free GPU memory"


def cpu_compute_type() -> str:
    import ctranslate2

    return "int8" if "int8" in ctranslate2.get_supported_compute_types("cpu") else "float32"


def recommend_profile(*, cpu_only: bool = False) -> tuple[WhisperProfile, str]:
    import psutil

    free_gpu, reason = 0, "CPU requested"
    if not cpu_only:
        try:
            free_gpu, reason = _gpu_memory()
        except (OSError, RuntimeError) as exc:
            free_gpu, reason = 0, f"CUDA is unavailable ({exc})"
    if free_gpu >= 4096:
        return WhisperProfile("large-v3-turbo", "cuda", "float16"), reason
    if free_gpu:
        reason += " (the Turbo recommendation needs 4 GiB free)"
    ram = psutil.virtual_memory().available / 1024**3
    precision = cpu_compute_type()
    small_ram = 3 if precision == "int8" else 4
    if ram >= small_ram:
        model = "small"
    elif ram >= 1.5:
        model = "base"
    else:
        model = "tiny"
    return WhisperProfile(model, "cpu", precision), f"{reason}. CPU selected with {ram:.1f} GiB of available system memory"


def cached_model(model: str) -> bool:
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = Path(download_model(model, local_files_only=True))
    except LocalEntryNotFoundError:
        return False
    return all((path / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json"))


def prepare_model(model: str) -> None:
    from faster_whisper.utils import download_model

    print(f"Downloading Whisper {model} (about {MODEL_SIZES[model]})...", flush=True)
    download_model(model)


def load_model(profile: WhisperProfile, *, local_files_only: bool) -> Any:
    require_local_engine()
    from faster_whisper import WhisperModel

    if profile.device == "cuda":
        register_cuda_dll_dirs()
    try:
        return WhisperModel(
            profile.model,
            device=profile.device,
            compute_type=profile.compute_type,
            cpu_threads=profile.cpu_threads,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        hint = " Check your CUDA 12/cuDNN 9 libraries." if profile.device == "cuda" else ""
        raise RuntimeError(
            f"Could not load Whisper {profile.model} on {profile.device} ({profile.compute_type}): {exc}. "
            f"Run '{cli_name()} setup --hearing' to check the model or choose CPU.{hint}"
        ) from exc


def transcribe_model(
    model: Any, path: Path, language: str | None, *, vad: bool = True, beam_size: int = 5, temperature: float | None = None
) -> str:
    kwargs = {"temperature": temperature} if temperature is not None else {}
    segments, _ = model.transcribe(str(path), language=language or None, vad_filter=vad, beam_size=beam_size, **kwargs)
    return "".join(segment.text for segment in segments).strip()


@lru_cache(maxsize=1)
def _local_model(profile: WhisperProfile) -> Any:
    return load_model(profile, local_files_only=True)


_local_lock = Lock()


def transcribe_local(profile: WhisperProfile, path: Path, language: str | None) -> str:
    # MCP tools can run concurrently. Load the model once and bound peak memory to one request.
    with _local_lock:
        return transcribe_model(_local_model(profile), path, language)
