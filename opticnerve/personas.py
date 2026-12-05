"""Persona packs: who the camera pet is (tone, words, emotions) for each language.

A pack is a folder with:
  persona.json          metadata, default name, ambient behavior flag and the
                        closed emotion table (emotion -> gesture + sound)
  prompt.<lang>.md      system prompt for LLM brains; {name} is the pet's name
  phrases.<lang>.json   short pre-written lines (name -> text)

Packaged packs live in opticnerve/data/personas/. A folder with the same name
in <bridge home>/personas/ replaces the packaged one entirely.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from . import paths
from .config import LANGUAGES, REALTIME_PROVIDERS, Config
from .errors import ConfigError

PERSONAS_DIR = "personas"
# Names of phrases (and of pet rules): lowercase words joined by dashes. Packs are meant
# to be shared, and a phrase name becomes a file name in the voice-line cache.
NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class Emotion:
    name: str
    gesture: str
    sound: str
    description: str


@dataclass(frozen=True)
class Persona:
    name: str
    folder: Path
    display_name: str
    description: str
    default_name: str
    ambient: bool
    voice: str
    emotions: Dict[str, Emotion]
    # The realtime voice per provider ("gemini": "Kore"), so every conversation sounds the same.
    realtime_voices: Dict[str, str] = field(default_factory=dict)

    def prompt(self, language: str, pet_name: str) -> str:
        path = self.folder / f"prompt.{language}.md"
        if not path.is_file():
            raise ConfigError(f"Persona '{self.name}' has no prompt for language '{language}': {path}")
        return path.read_text(encoding="utf-8").strip().replace("{name}", pet_name or self.default_name)

    def phrases(self, language: str) -> Dict[str, str]:
        path = self.folder / f"phrases.{language}.json"
        if not path.is_file():
            raise ConfigError(f"Persona '{self.name}' has no phrases for language '{language}': {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
        if not isinstance(raw, dict) or not all(isinstance(v, str) and v.strip() for v in raw.values()):
            raise ConfigError(f"Phrases file must map names to non-empty strings: {path}")
        phrases = {key: value.strip() for key, value in raw.items() if not key.startswith("_")}
        for key in phrases:
            if not NAME_RE.fullmatch(key):
                raise ConfigError(
                    f"Phrase names must be lowercase words joined by dashes, like good-morning; got {key!r} in {path}"
                )
        return phrases

    def public_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "default_name": self.default_name,
            "ambient": self.ambient,
            "voice": self.voice,
            "realtime_voices": dict(self.realtime_voices),
            "emotions": sorted(self.emotions),
            "languages": [lang for lang in LANGUAGES if (self.folder / f"prompt.{lang}.md").is_file()],
            "source": "user" if paths.home() in self.folder.parents else "packaged",
        }


def _persona_folders() -> Dict[str, Path]:
    folders: Dict[str, Path] = {}
    for root in (paths.data_file(PERSONAS_DIR), paths.user_override_file(PERSONAS_DIR)):
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir() and (child / "persona.json").is_file():
                    folders[child.name] = child
    return folders


def _load_persona_folder(name: str, folder: Path) -> Persona:
    meta_path = folder / "persona.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ConfigError(f"Persona metadata must be a JSON object: {meta_path}")
    raw_emotions = meta.get("emotions")
    if not isinstance(raw_emotions, dict) or not raw_emotions:
        raise ConfigError(f"Persona '{name}' needs a non-empty 'emotions' table: {meta_path}")
    emotions: Dict[str, Emotion] = {}
    for emotion_name, spec in raw_emotions.items():
        if not isinstance(spec, dict) or not spec.get("gesture") or not spec.get("sound"):
            raise ConfigError(f"Persona '{name}' emotion '{emotion_name}' needs 'gesture' and 'sound'")
        emotions[str(emotion_name)] = Emotion(
            name=str(emotion_name),
            gesture=str(spec["gesture"]),
            sound=str(spec["sound"]),
            description=str(spec.get("description", "")),
        )
    raw_voices = meta.get("realtime_voices", {})
    if not isinstance(raw_voices, dict) or not all(
        provider in REALTIME_PROVIDERS and isinstance(voice, str) and voice.strip() for provider, voice in raw_voices.items()
    ):
        raise ConfigError(
            f"Persona '{name}' realtime_voices must map providers ({', '.join(REALTIME_PROVIDERS)}) to voice names: {meta_path}"
        )
    return Persona(
        name=name,
        folder=folder,
        display_name=str(meta.get("display_name") or name),
        description=str(meta.get("description") or ""),
        default_name=str(meta.get("default_name") or name.capitalize()),
        ambient=bool(meta.get("ambient", False)),
        voice=str(meta.get("voice") or "default"),
        emotions=emotions,
        realtime_voices={provider: voice.strip() for provider, voice in raw_voices.items()},
    )


def list_personas() -> List[Dict[str, Any]]:
    return [_load_persona_folder(name, folder).public_dict() for name, folder in _persona_folders().items()]


def load_persona(name: str) -> Persona:
    folders = _persona_folders()
    if name not in folders:
        available = ", ".join(sorted(folders)) or "(none)"
        raise ConfigError(f"Unknown persona: {name}. Available: {available}")
    return _load_persona_folder(name, folders[name])


def active_persona(config: Config) -> Persona:
    return load_persona(config.persona)


def pet_name(config: Config, persona: Persona) -> str:
    return config.pet_name or persona.default_name
