"""The languages a voice conversation can be held in, as a phone offers them: one fixed language, or "auto" to
answer in whatever language each person speaks.

The voice brains take the language from their instructions; ElevenLabs Agents also set their speech recognition and
voice by it (``agent``), and the local name check transcribes with ``whisper``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

AUTO = "auto"


@dataclass(frozen=True)
class SpokenLanguage:
    code: str
    # In the instructions: "Speak {name}".
    name: str
    agent: str
    whisper: str


LANGUAGES = {
    language.code: language
    for language in (
        SpokenLanguage("en-US", "US English", "en", "en"),
        SpokenLanguage("en-GB", "British English", "en", "en"),
        SpokenLanguage("es-ES", "Spanish from Spain", "es", "es"),
        SpokenLanguage("es-419", "Latin American Spanish", "es", "es"),
        SpokenLanguage("pt-BR", "Brazilian Portuguese", "pt", "pt"),
        SpokenLanguage("pt-PT", "European Portuguese", "pt", "pt"),
        SpokenLanguage("fr", "French", "fr", "fr"),
        SpokenLanguage("de", "German", "de", "de"),
        SpokenLanguage("it", "Italian", "it", "it"),
        SpokenLanguage("nl", "Dutch", "nl", "nl"),
        SpokenLanguage("pl", "Polish", "pl", "pl"),
        SpokenLanguage("sv", "Swedish", "sv", "sv"),
        SpokenLanguage("da", "Danish", "da", "da"),
        SpokenLanguage("no", "Norwegian", "no", "no"),
        SpokenLanguage("fi", "Finnish", "fi", "fi"),
        SpokenLanguage("cs", "Czech", "cs", "cs"),
        SpokenLanguage("sk", "Slovak", "sk", "sk"),
        SpokenLanguage("ro", "Romanian", "ro", "ro"),
        SpokenLanguage("hu", "Hungarian", "hu", "hu"),
        SpokenLanguage("el", "Greek", "el", "el"),
        SpokenLanguage("bg", "Bulgarian", "bg", "bg"),
        SpokenLanguage("hr", "Croatian", "hr", "hr"),
        SpokenLanguage("uk", "Ukrainian", "uk", "uk"),
        SpokenLanguage("ru", "Russian", "ru", "ru"),
        SpokenLanguage("tr", "Turkish", "tr", "tr"),
        SpokenLanguage("ar", "Arabic", "ar", "ar"),
        SpokenLanguage("hi", "Hindi", "hi", "hi"),
        SpokenLanguage("ta", "Tamil", "ta", "ta"),
        SpokenLanguage("id", "Indonesian", "id", "id"),
        SpokenLanguage("ms", "Malay", "ms", "ms"),
        SpokenLanguage("fil", "Filipino", "fil", "tl"),
        SpokenLanguage("vi", "Vietnamese", "vi", "vi"),
        SpokenLanguage("ja", "Japanese", "ja", "ja"),
        SpokenLanguage("ko", "Korean", "ko", "ko"),
    )
}
# Every language an ElevenLabs agent may switch to while it follows the speaker.
AGENT_LANGUAGES = tuple(dict.fromkeys(language.agent for language in LANGUAGES.values()))


def configured(language: str) -> SpokenLanguage:
    """The server's own language (OPTICNERVE_LANGUAGE: en or es), used before anyone has spoken in "auto"."""
    return LANGUAGES["es-ES" if language == "es" else "en-US"]


def chosen(code: object) -> Optional[SpokenLanguage]:
    """The fixed language a phone asked for, or None for "auto"."""
    if code == AUTO:
        return None
    if not isinstance(code, str) or code not in LANGUAGES:
        raise ValueError(f"Unknown conversation language; use {AUTO} or one of: {', '.join(LANGUAGES)}")
    return LANGUAGES[code]


def instruction(language: Optional[SpokenLanguage], default: SpokenLanguage) -> str:
    """What the brain is told about the language it speaks."""
    if language is None:
        return (
            "Speak the language each person speaks to you, in their own regional variety when you can tell it, and "
            f"switch when they switch. Until someone speaks, use {default.name}."
        )
    return (
        f"Speak {language.name}, whatever language people speak to you: understand them and answer in {language.name}. "
        "If someone asks for another language, tell them it is chosen in the phone app's settings."
    )
