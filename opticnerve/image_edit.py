"""Edit a photo with an image model: same people, place and light, with the change an instruction asks for.

One synchronous call per picture, with the owner's own API key; nothing is saved. Providers (checked 2026-12-03):
  gemini      POST https://generativelanguage.googleapis.com/v1/models/{model}:generateContent (x-goog-api-key)
              parts: text, then inline_data {mime_type, data}; generationConfig.responseModalities [IMAGE],
              imageConfig {aspectRatio, imageSize}; the picture is candidates[0].content.parts[].inlineData.
              https://aistudio.google.com/docs/image-generation
              https://aistudio.google.com/api-reference/generate-content
  openai      POST https://api.openai.com/v1/images/edits (JSON): model, prompt, images [{image_url: data URL}],
              size WxH (GPT Image 2 models: edges multiples of 16), quality, output_format; data[0].b64_json.
              https://developers.openai.com/api/reference/resources/images/methods/edit
              A ChatGPT plan token cannot do this: image generation is an unsupported tool there.
              https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations
  elevenlabs  POST https://api.elevenlabs.io/v1/flows/image (xi-api-key): model_id, prompt, images
              [{type: inline_base64, content_base64, mime_type}], aspect_ratio, resolution -> {id, status};
              GET /v1/flows/image/{id} until completed (content_url, a signed URL) or failed. Needs a Pro plan.
              https://elevenlabs.io/docs/api-reference/flows/image/create
              https://elevenlabs.io/docs/api-reference/flows/image/get
"""

from __future__ import annotations

import base64
import time
from typing import Protocol
from urllib.parse import urlsplit

import requests

from .errors import ConfigError
from .images import image_mime_from_magic
from .proc import uv_sync_hint

DEFAULT_MODELS = {
    "gemini": "gemini-nano-banana-2.1",
    "openai": "gpt-image-2.6-sunburst",
    "elevenlabs": "gemini-3.1-flash-image",
}
TIMEOUT_SECONDS = 180
POLL_SECONDS = 2
MAX_SHOWN_BYTES = 1536 * 1024
# The ratios Gemini image models draw; a picture keeps the nearest one to its photo's.
GEMINI_RATIOS = ("16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "1:1")


class ImageEditor(Protocol):
    provider: str
    model: str

    def edit(self, images: list[bytes], prompt: str) -> bytes:
        """``images`` are JPEGs, the first one the photo to edit; returns the edited picture's bytes."""
        ...


def _libraries():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ConfigError(f"Suggestion pictures need OpenCV. {uv_sync_hint('companion')}") from exc
    return cv2, np


def _decode(data: bytes):
    cv2, np = _libraries()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("The image model returned a picture that cannot be read")
    return frame


def photo_size(jpeg: bytes) -> tuple[int, int]:
    height, width = _decode(jpeg).shape[:2]
    return width, height


def nearest_ratio(width: int, height: int, ratios: tuple[str, ...]) -> str:
    def distance(ratio: str) -> float:
        w, h = (int(part) for part in ratio.split(":"))
        return abs(w / h - width / height)

    return min(ratios, key=distance)


def as_jpeg(picture: bytes, side: int) -> bytes:
    """The picture as a JPEG for the phone: at most ``side`` pixels on its longest side and MAX_SHOWN_BYTES."""
    cv2, _ = _libraries()
    frame = _decode(picture)
    scale = side / max(frame.shape[:2])
    if scale < 1:
        frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    for quality in (88, 75, 60):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("The suggestion picture could not be encoded as JPEG")
        if len(encoded) <= MAX_SHOWN_BYTES:
            return encoded.tobytes()
    raise RuntimeError("The suggestion picture is too large to show")


def _require_jpegs(images: list[bytes]) -> None:
    if not images or any(image_mime_from_magic(image) != "image/jpeg" for image in images):
        raise ConfigError("An image edit needs one or more JPEG photos")


def _failure(provider: str, response: requests.Response) -> RuntimeError:
    """The provider's own error message, never the request (it carries the key)."""
    try:
        body = response.json()
    except ValueError:
        body = {}
    error = body.get("error") if isinstance(body, dict) else None
    detail = body.get("detail") if isinstance(body, dict) else None
    message = (
        error.get("message")
        if isinstance(error, dict)
        else detail.get("message")
        if isinstance(detail, dict)
        else str(detail or error or "")
    )
    return RuntimeError(f"{provider} answered {response.status_code}: {str(message)[:300] or response.reason}")


class GeminiEditor:
    provider = "gemini"
    url = "https://generativelanguage.googleapis.com/v1/models/{model}:generateContent"

    def __init__(self, api_key: str, model: str):
        self._key = api_key
        self.model = model

    def edit(self, images: list[bytes], prompt: str) -> bytes:
        _require_jpegs(images)
        parts = [{"text": prompt}] + [
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image).decode("ascii")}} for image in images
        ]
        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": nearest_ratio(*photo_size(images[0]), GEMINI_RATIOS), "imageSize": "1K"},
            },
        }
        response = requests.post(
            self.url.format(model=self.model), headers={"x-goog-api-key": self._key}, json=body, timeout=TIMEOUT_SECONDS
        )
        if response.status_code != 200:
            raise _failure("Gemini", response)
        reply = response.json()
        candidates = reply.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])
        blocked = (reply.get("promptFeedback") or {}).get("blockReason")
        finish = candidates[0].get("finishReason") if candidates else None
        said = " ".join(part["text"] for part in parts if isinstance(part.get("text"), str))[:200]
        raise RuntimeError(
            f"Gemini returned no picture ({blocked or finish or 'no reason given'})" + (f": {said}" if said else "")
        )


class OpenAIEditor:
    provider = "openai"
    url = "https://api.openai.com/v1/images/edits"

    def __init__(self, api_key: str, model: str):
        self._key = api_key
        self.model = model

    def edit(self, images: list[bytes], prompt: str) -> bytes:
        _require_jpegs(images)
        width, height = photo_size(images[0])
        # GPT Image 2 models take the photo's own size, in steps of 16 pixels, up to 3840x2160.
        scale = min(1.0, 3840 / max(width, height), 2160 / min(width, height))
        size = f"{int(width * scale) // 16 * 16}x{int(height * scale) // 16 * 16}"
        body = {
            "model": self.model,
            "prompt": prompt,
            "images": [{"image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")} for image in images],
            "size": size,
            "quality": "medium",
            "output_format": "jpeg",
            "n": 1,
        }
        response = requests.post(self.url, headers={"Authorization": f"Bearer {self._key}"}, json=body, timeout=TIMEOUT_SECONDS)
        if response.status_code != 200:
            raise _failure("OpenAI", response)
        data = response.json().get("data") or []
        if not data or not isinstance(data[0].get("b64_json"), str):
            raise RuntimeError("OpenAI returned no picture")
        return base64.b64decode(data[0]["b64_json"])


class ElevenLabsEditor:
    provider = "elevenlabs"
    url = "https://api.elevenlabs.io/v1/flows/image"

    def __init__(self, api_key: str, model: str):
        self._key = api_key
        self.model = model

    def edit(self, images: list[bytes], prompt: str) -> bytes:
        _require_jpegs(images)
        body = {
            "model_id": self.model,
            "prompt": prompt,
            "images": [
                {"type": "inline_base64", "content_base64": base64.b64encode(image).decode("ascii"), "mime_type": "image/jpeg"}
                for image in images
            ],
            "aspect_ratio": nearest_ratio(*photo_size(images[0]), GEMINI_RATIOS),
        }
        headers = {"xi-api-key": self._key}
        deadline = time.monotonic() + TIMEOUT_SECONDS
        response = requests.post(self.url, headers=headers, json=body, timeout=30)
        if response.status_code != 200:
            raise _failure("ElevenLabs", response)
        identity = response.json().get("id")
        if not isinstance(identity, str) or not identity:
            raise RuntimeError("ElevenLabs did not identify the picture it is making")
        while True:
            time.sleep(POLL_SECONDS)
            response = requests.get(f"{self.url}/{identity}", headers=headers, timeout=30)
            if response.status_code != 200:
                raise _failure("ElevenLabs", response)
            state = response.json()
            status = state.get("status")
            if status == "completed":
                break
            if status == "failed":
                raise RuntimeError(
                    f"ElevenLabs could not make the picture ({state.get('failure_reason')}): "
                    f"{str(state.get('error_message', ''))[:300]}"
                )
            if status not in ("pending", "generating"):
                raise RuntimeError(f"ElevenLabs reported an unknown picture status: {status!r}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"ElevenLabs did not finish the picture within {TIMEOUT_SECONDS} seconds")
        # A signed URL: it is fetched without the API key, which stays with ElevenLabs' own API.
        address = state.get("content_url")
        if not isinstance(address, str) or urlsplit(address).scheme != "https":
            raise RuntimeError("ElevenLabs did not give a secure address for the picture")
        picture = requests.get(address, timeout=60)
        if picture.status_code != 200 or not picture.content:
            raise RuntimeError(f"ElevenLabs' picture could not be downloaded ({picture.status_code})")
        return picture.content


EDITORS = {"gemini": GeminiEditor, "openai": OpenAIEditor, "elevenlabs": ElevenLabsEditor}
KEYS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "elevenlabs": "ELEVENLABS_API_KEY"}


def image_editor(config) -> ImageEditor | None:
    """The image model the owner chose for suggestion pictures (OPTICNERVE_SUGGESTION_PROVIDER), or None when off.
    Fails at once when its key is missing: no other provider stands in."""
    provider = config.suggestion_provider
    if provider == "off":
        return None
    key = {"gemini": config.gemini_api_key, "openai": config.openai_api_key, "elevenlabs": config.elevenlabs_api_key}[provider]
    if not key:
        raise ConfigError(f"OPTICNERVE_SUGGESTION_PROVIDER={provider} needs {KEYS[provider]} in the bridge home .env")
    return EDITORS[provider](key, config.suggestion_model or DEFAULT_MODELS[provider])
