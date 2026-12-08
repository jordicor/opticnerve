"""Short pre-written lines of the active persona, rendered once and replayed for free.

OPTICNERVE_SPEECH selects how lines sound:
  babble  local creature babble generated from the text (no API key, no words)
  voice   ElevenLabs TTS, cached as MP3 so replays cost no credits
"""

from __future__ import annotations

import hashlib
import json
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import paths
from .config import Config
from .errors import ConfigError
from .files import exclusive_lock, write_atomic
from .launcher import cli_name
from .personas import active_persona
from .speaker import send_audio_go2rtc
from .voice import fetch_elevenlabs_speech

# A builder holds the lock for at most one phrase at a time, including its TTS request.
PHRASE_LOCK_TIMEOUT_SECONDS = 90.0


def load_phrases(config: Config) -> Dict[str, str]:
    return active_persona(config).phrases(config.language)


def require_phrase(config: Config, name: str) -> str:
    phrases = load_phrases(config)
    if name not in phrases:
        available = ", ".join(sorted(phrases)) or "(none)"
        raise ConfigError(f"Unknown phrase: {name}. Available: {available}")
    return phrases[name]


def phrase_hash(config: Config, text: str, voice_id: str) -> str:
    payload = f"{text}|{voice_id}|{config.elevenlabs_model_id}|{config.elevenlabs_output_format}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def voice_cache_dir(config: Config) -> Path:
    return paths.voicelines_dir() / config.persona / config.language


def phrase_mp3_path(config: Config, name: str) -> Path:
    return voice_cache_dir(config) / f"{name}.mp3"


def phrase_index_path(config: Config) -> Path:
    return voice_cache_dir(config) / "index.json"


def _phrase_cache_lock(config: Config) -> AbstractContextManager[None]:
    path = paths.runtime_dir() / f"phrases-{config.persona}-{config.language}.lock"
    return exclusive_lock(path, PHRASE_LOCK_TIMEOUT_SECONDS, lambda: RuntimeError(f"Phrase cache is busy: {path}"))


def _read_phrase_index(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Phrase index must be a JSON object: {path}")
    return raw


def load_phrase_index(config: Config) -> Dict[str, Dict[str, str]]:
    with _phrase_cache_lock(config):
        return _read_phrase_index(phrase_index_path(config))


def _write_phrase_index(path: Path, index: Dict[str, Dict[str, str]]) -> None:
    write_atomic(path, json.dumps(index, indent=2, ensure_ascii=False).encode("utf-8"))


def phrase_voice_id(config: Config) -> str:
    return config.resolve_voice_id(active_persona(config).voice)


def phrase_is_cached(config: Config, name: str) -> bool:
    if config.speech == "babble":
        return True
    text = require_phrase(config, name)
    if not phrase_mp3_path(config, name).exists():
        return False
    entry = load_phrase_index(config).get(name)
    if not entry or not config.elevenlabs_api_key or not config.default_elevenlabs_voice():
        return False
    return entry.get("hash") == phrase_hash(config, text, phrase_voice_id(config))


def phrase_build(config: Config, only: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    if config.speech == "babble":
        raise ConfigError(
            "phrase-build is only needed with OPTICNERVE_SPEECH=voice; babble lines are generated locally on demand"
        )
    config.require_elevenlabs()
    phrases = load_phrases(config)
    if only is not None:
        require_phrase(config, only)
    voice_id = phrase_voice_id(config)
    index_path = phrase_index_path(config)
    built: List[str] = []
    skipped: List[str] = []
    for name in [only] if only is not None else list(phrases):
        text = phrases[name]
        digest = phrase_hash(config, text, voice_id)
        output = phrase_mp3_path(config, name)
        with _phrase_cache_lock(config):
            index = _read_phrase_index(index_path)
            previous_hash = index.get(name, {}).get("hash")
            if not force and previous_hash == digest and output.is_file():
                skipped.append(name)
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            audio = fetch_elevenlabs_speech(config, text, voice_id)
            if previous_hash is not None and previous_hash != digest:
                # Invalidate the old voice only after synthesis succeeds and before publishing the new audio.
                del index[name]
                _write_phrase_index(index_path, index)
            write_atomic(output, audio)
            index[name] = {"hash": digest, "text": text}
            _write_phrase_index(index_path, index)
            built.append(name)
    return {"persona": config.persona, "language": config.language, "built": built, "skipped": skipped}


def phrase_audio(config: Config, name: str) -> Path:
    text = require_phrase(config, name)
    if config.speech == "babble":
        from .sounds import babble_path

        return babble_path(config, text)
    if not phrase_is_cached(config, name):
        raise ConfigError(f"Phrase '{name}' is not cached for this voice. Run: {cli_name()} phrase-build --only {name}")
    return phrase_mp3_path(config, name)


def phrase_play(config: Config, name: str, no_send: bool, stream_name: Optional[str]) -> Dict[str, Any]:
    audio = phrase_audio(config, name)
    result: Dict[str, Any] = {"phrase": name, "speech": config.speech, "audio": str(audio)}
    if not no_send:
        result["go2rtc"] = send_audio_go2rtc(config, str(audio), stream_name)
    return result


def phrase_list(config: Config) -> List[Dict[str, Any]]:
    return [{"name": name, "text": text, "cached": phrase_is_cached(config, name)} for name, text in load_phrases(config).items()]
