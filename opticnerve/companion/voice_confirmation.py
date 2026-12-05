"""Voice approval for object tracking and camera settings, separate from identity."""

from __future__ import annotations

import re
import secrets
import time
import unicodedata
import uuid
from dataclasses import dataclass

from ..errors import ConfigError
from ..pin import DIGIT_WORDS, spoken_digits
from .audio_routes import device_key

CONFIRM_SECONDS = 45.0
SELECTION_SECONDS = 30.0
AUTHORIZATION_SECONDS = (0, 300, 600, 900, 1800, 3600)


@dataclass(frozen=True)
class VoiceCommandPolicy:
    require_headset: bool = True
    require_confirmation: bool = True
    authorization_seconds: int = 0

    def __post_init__(self):
        if type(self.require_headset) is not bool or type(self.require_confirmation) is not bool:
            raise ConfigError("Voice command headset and confirmation options must be boolean")
        if type(self.authorization_seconds) is not int or self.authorization_seconds not in AUTHORIZATION_SECONDS:
            raise ConfigError("Choose confirmation every time, or authorization for 5, 10, 15, 30 or 60 minutes")

    @classmethod
    def read(cls, value: object) -> VoiceCommandPolicy:
        if not isinstance(value, dict) or set(value) != {"require_headset", "require_confirmation", "authorization_seconds"}:
            raise ConfigError("Voice commands need explicit headset, confirmation and authorization duration settings")
        return cls(**value)


def audio_identity(state: dict) -> tuple[str, str, str, int]:
    return state["session"], state["input"]["key"], state["output"]["key"], state["route_revision"]


def validate_voice_guard(value: object) -> None:
    if not isinstance(value, dict) or set(value) != {"audio", "expires_ns"}:
        raise ConfigError("A voice command needs its confirmed audio route and phone-clock expiry")
    audio = value["audio"]
    if (
        not isinstance(audio, (list, tuple))
        or len(audio) != 4
        or not isinstance(audio[0], str)
        or not re.fullmatch(r"[0-9a-f-]{36}", audio[0])
        or type(audio[3]) is not int
        or not 0 <= audio[3] <= 0xFFFFFFFF
        or type(value["expires_ns"]) is not int
        or not 0 < value["expires_ns"] < 2**63
    ):
        raise ConfigError("Invalid voice command route or expiry")
    device_key(audio[1], "input")
    device_key(audio[2], "output")


def object_description(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 240:
        raise ConfigError("Describe the requested object in 1 to 240 characters")
    return value.strip()


def confirmation_digits(text: str) -> str | None:
    """Accept a short affirmative reply, not a number quoted inside another request."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = " ".join(text.split())
    text = re.sub(
        r"^(?:(?:yes|si|okay|ok|confirm|confirmed|vale|confirmo|adelante|eh|uh|um)\s+)*"
        r"(?:(?:el codigo es(?: el)?|(?:the )?code is)\s+)?",
        "",
        text,
    )
    if re.fullmatch(r"[0-9 ]+", text):
        digits = text.replace(" ", "")
        return digits if len(digits) == 2 else None
    if text and all(word in DIGIT_WORDS or word in {"and", "y"} for word in text.split()):
        numbers = spoken_digits(text)
        if len(numbers) == 1 and len(numbers[0]) == 2:
            return numbers[0]
    ones_en = "zero one two three four five six seven eight nine".split()
    ones_es = "cero uno dos tres cuatro cinco seis siete ocho nueve".split()
    teens_en = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    teens_es = "diez once doce trece catorce quince dieciseis diecisiete dieciocho diecinueve".split()
    twenties_es = (
        "veinte veintiuno veintidos veintitres veinticuatro veinticinco veintiseis veintisiete veintiocho veintinueve".split()
    )
    tens_en = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
    tens_es = ("", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
    for number in range(10, 100):
        tens, ones = divmod(number, 10)
        en = teens_en[ones] if tens == 1 else tens_en[tens] + (" " + ones_en[ones] if ones else "")
        if tens == 1:
            es = teens_es[ones]
        elif tens == 2:
            es = twenties_es[ones]
        else:
            es = tens_es[tens] + (" y " + ones_es[ones] if ones else "")
        if text in {en, es}:
            return str(number)
    return None


@dataclass
class VoiceRequest:
    description: str
    identity: str
    audio: tuple[str, str, str, int]
    deadline: float
    code: str | None
    issued_turn: int | None = None
    approved: bool = False
    consumed: bool = False
    setting: tuple[str, str] | None = None
    phone_deadline_ns: int = 0

    @classmethod
    def create(
        cls,
        description: str,
        audio: dict,
        policy: VoiceCommandPolicy,
        *,
        authorized: bool = False,
        setting: tuple[str, str] | None = None,
    ) -> VoiceRequest:
        description = object_description(description)
        code = str(10 + secrets.randbelow(90)) if policy.require_confirmation and not authorized else None
        return cls(
            description,
            uuid.uuid4().hex,
            audio_identity(audio),
            float("inf") if code else time.monotonic() + SELECTION_SECONDS,
            code,
            approved=code is None,
            setting=setting,
            phone_deadline_ns=audio["observed_ns"] + int(SELECTION_SECONDS * 1e9) if code is None else 0,
        )

    def guard(self) -> dict:
        return {"audio": self.audio, "expires_ns": self.phone_deadline_ns}

    def require(self, identity: str, *, approved: bool = False) -> None:
        if self.consumed:
            raise ConfigError("This voice request was already used; request a new command")
        if identity != self.identity or time.monotonic() >= self.deadline:
            raise ConfigError("This voice request expired or was replaced; request a new command")
        if approved and not self.approved:
            raise ConfigError("Wait for the spoken confirmation before executing this command")

    def result(self) -> dict:
        result = {
            "request_id": self.identity,
            "command_description": self.description,
            "confirmation_required": self.code is not None and not self.approved,
        }
        if self.setting is not None:
            result["requested_setting"] = {"setting": self.setting[0], "value": self.setting[1]}
        if result["confirmation_required"]:
            result.update(
                confirmation_code=self.code,
                confirmation_expires_in_seconds=CONFIRM_SECONDS
                if self.issued_turn is None
                else max(0, round(self.deadline - time.monotonic(), 1)),
            )
        elif self.approved:
            result["selection_expires_in_seconds"] = max(0, round(self.deadline - time.monotonic(), 1))
        return result
