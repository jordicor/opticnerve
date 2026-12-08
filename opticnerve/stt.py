from __future__ import annotations

import json
import math
import mimetypes
import sys
import tempfile
import wave
from array import array
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional
from urllib.parse import quote, urlsplit

import requests

from . import paths
from .config import DEFAULT_STT_BACKEND, STT_BACKENDS, Config, resolve_out
from .errors import ConfigError
from .launcher import cli_name
from .local_whisper import require_local_engine, transcribe_local
from .media import listen, parse_media_source
from .security import mask_secret

VAD_FRAME_MS = 30


class Transcription(NamedTuple):
    text: str
    backend: str


def elevenlabs_transcription(
    config: Config,
    path: Path,
    language_code: Optional[str],
    diarize: bool,
    tag_audio_events: bool,
) -> Dict[str, Any]:
    config.require_elevenlabs_stt()
    with path.open("rb") as file_obj:
        files = {"file": (path.name, file_obj)}
        data: Dict[str, Any] = {
            "model_id": config.elevenlabs_stt_model_id,
            "diarize": str(diarize).lower(),
            "tag_audio_events": str(tag_audio_events).lower(),
        }
        if language_code:
            data["language_code"] = language_code
        response = requests.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": config.elevenlabs_api_key},
            data=data,
            files=files,
            timeout=180,
        )

    if response.status_code >= 400:
        raise RuntimeError(f"ElevenLabs STT error {response.status_code}: {response.text[:500]}")
    return response.json()


def make_hear(
    config: Config,
    seconds: float,
    stream: Optional[str],
    audio_source: Optional[str],
    transcribe: bool,
    backend: Optional[str],
    stt_url: Optional[str],
    language_code: Optional[str],
) -> Dict[str, Any]:
    source = parse_media_source(audio_source or config.audio_source, "audio")
    audio_path = listen(config, None, seconds, stream, audio_source)
    result: Dict[str, Any] = {"audio": str(audio_path), "source": source.public_dict()}
    if transcribe:
        transcript_path = transcribe_file(config, str(audio_path), None, language_code, backend, stt_url, False, True)
        result["transcript"] = str(transcript_path)
        result["transcript_text"] = str(transcript_path.with_suffix(".txt"))
    return result


def resolve_stt_backend(config: Config, backend: Optional[str]) -> str:
    selected = (backend or config.stt_backend or DEFAULT_STT_BACKEND).strip().lower()
    if selected not in STT_BACKENDS:
        raise ConfigError(f"Unsupported STT backend: {selected}. Use one of: {', '.join(STT_BACKENDS)}")
    return selected


def resolve_optional_stt_url(config: Config, stt_url: Optional[str]) -> Optional[str]:
    selected = (stt_url or config.stt_url or "").strip()
    return selected.rstrip("/") if selected else None


def resolve_stt_url(config: Config, stt_url: Optional[str]) -> str:
    selected = (stt_url or config.stt_url or "").strip()
    if not selected:
        raise ConfigError("Missing --stt-url or OPTICNERVE_STT_URL for local-http STT")
    return selected.rstrip("/")


def stt_health_url(stt_url: str) -> str:
    suffix = "/v1/audio/transcriptions"
    parsed = urlsplit(stt_url)
    path = parsed.path.rstrip("/").removesuffix(suffix).rstrip("/") + "/health"
    return parsed._replace(path=path, fragment="").geturl()


def stt_model_name(config: Config, backend: str) -> Optional[str]:
    if backend == "local-http":
        return config.stt_http_model
    if backend == "local-whisper" and config.whisper_profile:
        return config.whisper_profile.model
    if backend == "elevenlabs":
        return config.elevenlabs_stt_model_id
    if backend == "openai":
        return config.openai_stt_model
    if backend == "deepgram":
        return config.deepgram_stt_model
    return None


def stt_backend_is_configured(config: Config, backend: str, stt_url: Optional[str]) -> bool:
    if backend == "local-whisper":
        return config.whisper_profile is not None
    if backend == "local-http":
        return bool(stt_url)
    if backend == "elevenlabs":
        return bool(config.elevenlabs_api_key)
    if backend == "openai":
        return bool(config.openai_api_key)
    if backend == "deepgram":
        return bool(config.deepgram_api_key)
    return False


def require_stt_backend_config(config: Config, backend: str, stt_url: Optional[str]) -> None:
    if backend == "local-whisper":
        if not config.whisper_profile:
            raise ConfigError(f"Configure local speech recognition with '{cli_name()} setup --hearing'.")
        require_local_engine()
    elif backend == "local-http":
        if not stt_url:
            raise ConfigError("Missing --stt-url or OPTICNERVE_STT_URL for backend local-http")
    elif backend == "elevenlabs":
        config.require_elevenlabs_stt()
    elif backend == "openai":
        config.require_openai_stt()
    elif backend == "deepgram":
        config.require_deepgram_stt()
    else:
        raise ConfigError(f"Unsupported STT backend: {backend}")


def require_stt_runtime_config(config: Config, backend: str, stt_url: Optional[str]) -> None:
    if stt_backend_is_configured(config, backend, stt_url):
        require_stt_backend_config(config, backend, stt_url)
        return
    if config.stt_fallback_enabled:
        for candidate in STT_BACKENDS:
            if candidate != backend and stt_backend_is_configured(config, candidate, stt_url):
                return
    require_stt_backend_config(config, backend, stt_url)


def stt_backend_order(config: Config, primary: str, stt_url: Optional[str]) -> List[str]:
    ordered = [primary]
    if config.stt_fallback_enabled:
        for backend in STT_BACKENDS:
            if backend != primary and stt_backend_is_configured(config, backend, stt_url):
                ordered.append(backend)
    return ordered


def stt_public_config(config: Config, backend: str, stt_url: Optional[str]) -> Dict[str, Any]:
    result = {
        "backend": backend,
        "fallback_enabled": config.stt_fallback_enabled,
        "model": stt_model_name(config, backend),
        "stt_url": mask_secret(stt_url or "") if backend == "local-http" else None,
        "configured": stt_backend_is_configured(config, backend, stt_url),
    }
    if backend == "local-whisper" and config.whisper_profile:
        result.update(device=config.whisper_profile.device, compute_type=config.whisper_profile.compute_type)
    return result


def check_speech_connection(config: Config, backend: str) -> None:
    """Check the chosen service without uploading audio or requesting inference."""
    headers: Dict[str, str] = {}
    if backend == "local-http":
        url = stt_health_url(config.stt_url.rstrip("/"))
    elif backend == "openai":
        url = "https://api.openai.com/v1/models/" + quote(config.openai_stt_model, safe="")
        headers = {"Authorization": f"Bearer {config.openai_api_key}"}
    elif backend == "deepgram":
        url = "https://api.deepgram.com/v1/auth/token"
        headers = {"Authorization": f"Token {config.deepgram_api_key}"}
    elif backend == "elevenlabs":
        url = "https://api.elevenlabs.io/v1/models"
        headers = {"xi-api-key": config.elevenlabs_api_key}
    else:
        raise ConfigError(f"Unsupported network speech service: {backend}")
    response = requests.get(url, headers=headers, timeout=10, allow_redirects=False)
    if not 200 <= response.status_code < 300:
        raise ConfigError(
            f"Connection check returned HTTP {response.status_code}. Check the address or API key. "
            "If the server only supports transcription, choose the example clip instead."
        )


def stt_check(
    config: Config,
    backend: Optional[str],
    stt_url: Optional[str],
    audio_file: Optional[str],
    language: Optional[str],
) -> Dict[str, Any]:
    selected_backend = resolve_stt_backend(config, backend)
    selected_url = resolve_optional_stt_url(config, stt_url)
    result: Dict[str, Any] = {
        **stt_public_config(config, selected_backend, selected_url),
        "language": language,
    }
    if selected_backend == "local-http":
        require_stt_backend_config(config, selected_backend, selected_url)
        health_response = requests.get(stt_health_url(selected_url), timeout=10)
        health_ok = health_response.status_code < 400
        try:
            health_body: Any = health_response.json()
        except ValueError:
            health_body = health_response.text[:500]
        result.update(
            {
                "health_url": stt_health_url(selected_url),
                "health_ok": health_ok,
                "health_status": health_response.status_code,
                "health": health_body,
            }
        )
        if not health_ok and not (audio_file and health_response.status_code in (404, 405)):
            return result
    else:
        require_stt_backend_config(config, selected_backend, selected_url)
    if audio_file:
        path = paths.resolve_cwd_path(audio_file)
        if not path.exists():
            raise RuntimeError(f"Audio file does not exist: {path}")
        result["audio"] = str(path)
        transcript = stt_transcribe(config, selected_backend, path, language, selected_url)
        result["text"] = transcript.text
        result["transcription_backend"] = transcript.backend
    return result


def wav_vad_stats(wav_path: Path, threshold: float, min_voiced_ratio: float) -> Dict[str, Any]:
    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)
    if sample_width != 2:
        raise RuntimeError(f"VAD expects 16-bit PCM WAV, got sample width {sample_width}")
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if channels > 1:
        mono = array("h", (samples[i] for i in range(0, len(samples), channels)))
    else:
        mono = samples
    if not mono:
        return {
            "duration_seconds": 0.0,
            "sample_rate": sample_rate,
            "rms": 0.0,
            "peak": 0.0,
            "threshold": threshold,
            "voiced_frames": 0,
            "total_frames": 0,
            "voiced_ratio": 0.0,
            "speech_like": False,
        }

    frame_size = max(1, int(sample_rate * VAD_FRAME_MS / 1000))
    total_energy = 0.0
    peak = 0
    voiced_frames = 0
    total_frames = 0
    for offset in range(0, len(mono), frame_size):
        chunk = mono[offset : offset + frame_size]
        if not chunk:
            continue
        squared = sum(sample * sample for sample in chunk)
        total_energy += squared
        chunk_rms = math.sqrt(squared / len(chunk)) / 32768.0
        if chunk_rms >= threshold:
            voiced_frames += 1
        total_frames += 1
        peak = max(peak, max(abs(sample) for sample in chunk))
    rms = math.sqrt(total_energy / len(mono)) / 32768.0
    voiced_ratio = voiced_frames / total_frames if total_frames else 0.0
    return {
        "duration_seconds": frame_count / sample_rate if sample_rate else 0.0,
        "sample_rate": sample_rate,
        "rms": round(rms, 6),
        "peak": round(peak / 32768.0, 6),
        "threshold": threshold,
        "voiced_frames": voiced_frames,
        "total_frames": total_frames,
        "voiced_ratio": round(voiced_ratio, 6),
        "speech_like": voiced_ratio >= min_voiced_ratio,
    }


def stt_local_http(stt_url: str, wav_path: Path, language: Optional[str], model: str) -> str:
    with wav_path.open("rb") as file_obj:
        files = {"file": (wav_path.name, file_obj)}
        data: Dict[str, str] = {"model": model}
        if language:
            data["language"] = language
        response = requests.post(stt_url, data=data, files=files, timeout=120)
    if response.status_code >= 400:
        raise RuntimeError(f"local-http STT error {response.status_code}: {response.text[:500]}")
    return str(response.json().get("text", "")).strip()


def stt_openai(config: Config, audio_path: Path, language: Optional[str]) -> str:
    config.require_openai_stt()
    with audio_path.open("rb") as file_obj:
        files = {"file": (audio_path.name, file_obj)}
        data: Dict[str, str] = {
            "model": config.openai_stt_model,
            "response_format": "json",
        }
        if language:
            data["language"] = language
        response = requests.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {config.openai_api_key}"},
            data=data,
            files=files,
            timeout=180,
        )
    if response.status_code >= 400:
        raise RuntimeError(f"OpenAI STT error {response.status_code}: {response.text[:500]}")
    return str(response.json().get("text", "")).strip()


def stt_deepgram(config: Config, audio_path: Path, language: Optional[str]) -> str:
    config.require_deepgram_stt()
    content_type = mimetypes.guess_type(audio_path.name)[0] or "audio/wav"
    params: Dict[str, str] = {
        "model": config.deepgram_stt_model,
        "smart_format": "true",
        "punctuate": "true",
    }
    if language:
        params["language"] = language
    with audio_path.open("rb") as file_obj:
        response = requests.post(
            "https://api.deepgram.com/v1/listen",
            params=params,
            headers={
                "Authorization": f"Token {config.deepgram_api_key}",
                "Content-Type": content_type,
            },
            data=file_obj,
            timeout=180,
        )
    if response.status_code >= 400:
        raise RuntimeError(f"Deepgram STT error {response.status_code}: {response.text[:500]}")
    payload = response.json()
    try:
        return str(payload["results"]["channels"][0]["alternatives"][0].get("transcript", "")).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Deepgram STT returned an unexpected response: {json.dumps(payload)[:500]}") from exc


def stt_transcribe_once(
    config: Config,
    backend: str,
    audio_path: Path,
    language: Optional[str],
    stt_url: Optional[str],
) -> str:
    require_stt_backend_config(config, backend, stt_url)
    if backend == "local-whisper":
        assert config.whisper_profile is not None
        return transcribe_local(config.whisper_profile, audio_path, language)
    if backend == "local-http":
        assert stt_url is not None
        return stt_local_http(stt_url, audio_path, language, config.stt_http_model)
    if backend == "elevenlabs":
        payload = elevenlabs_transcription(config, audio_path, language, False, False)
        return str(payload.get("text", "")).strip()
    if backend == "openai":
        return stt_openai(config, audio_path, language)
    if backend == "deepgram":
        return stt_deepgram(config, audio_path, language)
    raise ConfigError(f"Unsupported STT backend: {backend}")


def stt_transcribe(
    config: Config,
    backend: str,
    audio_path: Path,
    language: Optional[str],
    stt_url: Optional[str],
) -> Transcription:
    errors: List[str] = []
    for candidate in stt_backend_order(config, backend, stt_url):
        try:
            text = stt_transcribe_once(config, candidate, audio_path, language, stt_url)
            return Transcription(text, candidate)
        except Exception as exc:
            if not config.stt_fallback_enabled:
                raise
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("All STT backends failed: " + "; ".join(errors))


def transcribe_file(
    config: Config,
    audio_file: str,
    out: Optional[str],
    language: Optional[str],
    backend: Optional[str],
    stt_url: Optional[str],
    diarize: bool,
    tag_audio_events: bool,
) -> Path:
    selected_backend = resolve_stt_backend(config, backend)
    selected_url = resolve_optional_stt_url(config, stt_url)
    path = paths.resolve_cwd_path(audio_file)
    if not path.is_file():
        raise RuntimeError(f"Audio file does not exist: {path}")

    output = resolve_out(config, out, ".transcript.json", "transcript")
    text_path = output.with_suffix(".txt")
    if output == text_path:
        raise ConfigError("--out would overwrite the plain-text transcript. Use a .json filename.")
    if selected_backend == "elevenlabs":
        payload = elevenlabs_transcription(config, path, language, diarize, tag_audio_events)
    else:
        transcript = stt_transcribe(config, selected_backend, path, language, selected_url)
        payload = {
            "backend": transcript.backend,
            "model": stt_model_name(config, transcript.backend),
            "language": language,
            "text": transcript.text,
        }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    text_path.write_text(str(payload.get("text", "")).strip() + "\n", encoding="utf-8")
    return output


@contextmanager
def temporary_wav(prefix: str) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(dir=paths.runtime_dir(), prefix=prefix, suffix=".wav", delete=False) as handle:
        wav_path = Path(handle.name)
    try:
        yield wav_path
    finally:
        wav_path.unlink(missing_ok=True)


def capture_and_transcribe(
    config: Config,
    *,
    backend: Optional[str],
    stt_url: Optional[str],
    seconds: float,
    stream: Optional[str],
    audio_source: Optional[str],
    language: Optional[str],
    prefix: str,
) -> str:
    selected_backend = resolve_stt_backend(config, backend)
    effective_stt_url = resolve_optional_stt_url(config, stt_url)
    require_stt_runtime_config(config, selected_backend, effective_stt_url)
    with temporary_wav(prefix) as wav_path:
        listen(config, str(wav_path), seconds, stream, audio_source)
        return stt_transcribe(config, selected_backend, wav_path, language, effective_stt_url).text
