"""Speech output: ElevenLabs TTS/music, and the speech mode switch used by every brain."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from . import paths
from .config import Config, resolve_out
from .errors import ConfigError
from .files import write_atomic
from .security import mask_secret
from .speaker import send_audio_go2rtc

ELEVENLABS_API = "https://api.elevenlabs.io/v1"
SPEECH_CACHE_LIMIT = 300
# Stage directions a model may write around its words: *beeps happily*, [pause].
STAGE_DIRECTION_RE = re.compile(r"\*[^*\n]{0,80}\*|\[[^\]\n]{0,80}\]")
# Emoji glue: variation selector 16 and the zero-width joiner (skin tones are "Sk" symbols).
EMOJI_JOINERS = {chr(0xFE0F), chr(0x200D)}


def plain_words(text: str) -> List[str]:
    """Spoken words ignoring case, accents and punctuation."""
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(ch))
    return re.findall(r"[^\W_]+", folded)


def spoken_text(text: str) -> str:
    """The words to say aloud: stage directions and emoji removed, whitespace collapsed."""
    text = STAGE_DIRECTION_RE.sub(" ", text)
    text = "".join(ch for ch in text if ch not in EMOJI_JOINERS and unicodedata.category(ch) not in ("So", "Sk"))
    return " ".join(text.split())


def fetch_elevenlabs_speech(config: Config, text: str, voice_id: str) -> bytes:
    url = f"{ELEVENLABS_API}/text-to-speech/{voice_id}?output_format={quote(config.elevenlabs_output_format)}"
    response = requests.post(
        url,
        headers={
            "xi-api-key": config.elevenlabs_api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json={
            "text": text,
            "model_id": config.elevenlabs_model_id,
        },
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"ElevenLabs error {response.status_code}: {mask_secret(response.text[:500])}")
    return response.content


def elevenlabs_tts(config: Config, text: str, out: Optional[str], voice: Optional[str] = None) -> Path:
    voice_id = config.resolve_voice_id(voice)
    output = resolve_out(config, out, ".mp3", "tts")
    audio = fetch_elevenlabs_speech(config, text, voice_id)
    write_atomic(output, audio)
    return output


def elevenlabs_music(
    config: Config,
    prompt: str,
    out: Optional[str],
    seconds: float,
    instrumental: bool,
    seed: Optional[int],
) -> Path:
    config.require_elevenlabs_key()
    if seconds < 3 or seconds > 60:
        raise ConfigError("Music length for camera use must be between 3 and 60 seconds")

    output = resolve_out(config, out, ".mp3", "music")
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "music_length_ms": int(seconds * 1000),
        "model_id": config.elevenlabs_music_model_id,
        "force_instrumental": instrumental,
    }
    if seed is not None:
        payload["seed"] = seed

    response = requests.post(
        f"{ELEVENLABS_API}/music",
        params={"output_format": config.elevenlabs_music_output_format},
        headers={
            "xi-api-key": config.elevenlabs_api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json=payload,
        timeout=180,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"ElevenLabs Music error {response.status_code}: {mask_secret(response.text[:500])}")
    write_atomic(output, response.content)
    return output


def elevenlabs_remote_voices(config: Config) -> List[Dict[str, Any]]:
    """Voices available in the user's ElevenLabs account, to pick an ELEVENLABS_VOICE_ID."""
    config.require_elevenlabs_key()
    response = requests.get(f"{ELEVENLABS_API}/voices", headers={"xi-api-key": config.elevenlabs_api_key}, timeout=30)
    if response.status_code >= 400:
        raise RuntimeError(f"ElevenLabs error {response.status_code}: {mask_secret(response.text[:500])}")
    voices = response.json().get("voices") or []
    return [
        {
            "voice_id": voice.get("voice_id"),
            "name": voice.get("name"),
            "category": voice.get("category"),
            "labels": voice.get("labels") or {},
        }
        for voice in voices
        if isinstance(voice, dict)
    ]


def speech_cache_dir() -> Path:
    path = paths.runtime_dir() / "speech"
    path.mkdir(parents=True, exist_ok=True)
    return path


def prune_speech_cache(directory: Path) -> None:
    files = sorted(directory.glob("*.*"), key=lambda item: item.stat().st_mtime, reverse=True)
    for stale in files[SPEECH_CACHE_LIMIT:]:
        stale.unlink(missing_ok=True)


def tts_cached(config: Config, text: str, voice: Optional[str]) -> Path:
    """TTS a free-form line once; identical lines with the same voice are replayed from cache.

    The file must outlive the HTTP call to go2rtc because go2rtc reads it while playing.
    """
    voice_id = config.resolve_voice_id(voice)
    key = hashlib.sha256(
        f"{text}|{voice_id}|{config.elevenlabs_model_id}|{config.elevenlabs_output_format}".encode("utf-8")
    ).hexdigest()[:32]
    directory = speech_cache_dir()
    output = directory / f"{key}.mp3"
    if not output.exists():
        elevenlabs_tts(config, text, str(output), voice_id)
        prune_speech_cache(directory)
    return output


def require_spoken_text(text: str) -> str:
    """The words of a line that would be spoken; ConfigError when nothing is left to say."""
    text = spoken_text(text)
    if not text:
        raise ConfigError("Speech text must contain words (stage directions and emoji are not spoken)")
    return text


def speech_audio(config: Config, text: str, voice: Optional[str] = None) -> Path:
    """Render one spoken line in the configured speech mode (voice or babble)."""
    text = require_spoken_text(text)
    if config.speech == "voice":
        return tts_cached(config, text, voice)
    from .sounds import babble_path

    return babble_path(config, text)


def speak_text(
    config: Config,
    text: str,
    voice: Optional[str],
    stream_name: Optional[str],
) -> Dict[str, Any]:
    audio = speech_audio(config, text, voice)
    response = send_audio_go2rtc(config, str(audio), stream_name)
    return {"speech": config.speech, "audio": str(audio), "go2rtc": response}
