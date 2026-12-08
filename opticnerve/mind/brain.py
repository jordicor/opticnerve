"""Brains for the inner mind: one call with instructions, a situation and camera frames, text back.

chatgpt  the ChatGPT plan you signed in with ('chatgpt login'), Responses API
ollama   any Ollama vision model (OPTICNERVE_OLLAMA_URL), with thinking off
openai   any OpenAI-compatible server with a vision model (LM Studio, llama.cpp, vLLM...):
         --mind-url http://host:port/v1 --mind-model NAME, and OPTICNERVE_MIND_API_KEY if it needs one
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import requests

from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..security import mask_secret

MIND_BRAINS = ("chatgpt", "ollama", "openai")
DEFAULT_CHATGPT_MODEL = "gpt-6-luna"
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
DEFAULT_REASONING_EFFORT = "low"
# The Responses field Codex sends for Fast mode (it uses the plan 2.5x faster).
FAST_SERVICE_TIER = "priority"
# Room for a reasoning model's thoughts before the JSON decision.
OPENAI_MAX_TOKENS = 1500
OPENAI_TEMPERATURE = 0.7
TIMEOUT_SECONDS = (15, 120)


class ChatGPTMind:
    """The inner mind on the ChatGPT plan (sign in once with 'opticnerve chatgpt login')."""

    name = "chatgpt"

    def __init__(self, model: Optional[str], effort: Optional[str] = None, fast: bool = False):
        """``fast`` asks for the priority tier (Codex's Fast mode): quicker, and it uses the plan faster."""
        from ..brains import chatgpt_auth as auth

        self._auth = auth
        self.account, token = auth.access()
        wanted = model or DEFAULT_CHATGPT_MODEL
        entry = next((m for m in auth.models(token) if m["slug"] == wanted), None)
        if entry is None:
            raise ConfigError(
                f"{wanted} is not available for your ChatGPT plan. Run '{cli_name()} chatgpt models' for available IDs."
            )
        modalities = entry.get("input_modalities")
        if isinstance(modalities, list) and "image" not in modalities:
            raise ConfigError(
                f"{wanted} does not accept images; the inner mind needs a model that sees. Choose another --mind-model."
            )
        self.model = wanted
        self.effort = effort or DEFAULT_REASONING_EFFORT
        self.fast = fast

    def think(self, instructions: str, prompt: str, images: Sequence[str] = ()) -> str:
        """``images`` are base64 JPEGs, sent in order after the prompt."""
        from ..brains.chatgpt import completed_output

        auth = self._auth
        _, token = auth.access(self.account)
        content: List[Dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.extend({"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"} for image in images)
        payload = {
            "model": self.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "tools": [],
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": self.effort},
        }
        if self.fast:
            payload["service_tier"] = FAST_SERVICE_TIER
        with requests.post(
            auth.API + "/responses",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            stream=True,
            timeout=TIMEOUT_SECONDS,
            allow_redirects=False,
        ) as response:
            auth.check_response(response)
            items = completed_output(response)
        text = [
            part["text"]
            for item in items
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        ]
        reply = "\n".join(text).strip()
        if not reply:
            raise RuntimeError("ChatGPT answered the inner mind with no text")
        return reply


class OllamaMind:
    """The inner mind on an Ollama vision model, local or on another machine of your network."""

    name = "ollama"

    def __init__(self, config: Config, model: Optional[str], url: Optional[str] = None):
        self.config = config
        self.model = model or config.ollama_model
        self.url = (url or config.ollama_url).rstrip("/")

    def think(self, instructions: str, prompt: str, images: Sequence[str] = ()) -> str:
        from ..brains.ollama import ollama_chat

        user: Dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user["images"] = list(images)
        message = ollama_chat(
            self.config,
            [{"role": "system", "content": instructions}, user],
            [],
            ollama_url=self.url,
            model=self.model,
            thinking=False,
        )
        reply = str(message.get("content") or "").strip()
        if not reply:
            raise RuntimeError(f"Ollama ({self.model}) answered the inner mind with no text")
        return reply


class OpenAICompatibleMind:
    """The inner mind on any server speaking the OpenAI chat completions API, with a vision model.

    No JSON mode is requested: some servers reject it together with an image; the decision is
    read from the text. reasoning_effort is sent only when --mind-effort is given."""

    name = "openai"

    def __init__(self, url: Optional[str], model: Optional[str], effort: Optional[str] = None, key: str = ""):
        if not url or not model:
            raise ConfigError("--mind openai needs --mind-url (the server's /v1 URL) and --mind-model")
        self.url = url.rstrip("/")
        self.model = model
        self.effort = effort
        self._key = key

    def think(self, instructions: str, prompt: str, images: Sequence[str] = ()) -> str:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}} for image in images)
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
            "max_tokens": OPENAI_MAX_TOKENS,
            "temperature": OPENAI_TEMPERATURE,
        }
        if self.effort:
            body["reasoning_effort"] = self.effort
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        endpoint = f"{self.url}/chat/completions"
        try:
            response = requests.post(endpoint, json=body, headers=headers, timeout=TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            raise RuntimeError(f"The inner-mind request to {mask_secret(endpoint)} failed: {mask_secret(str(exc))}") from exc
        if response.status_code >= 400:
            raise RuntimeError(f"The inner-mind server answered {response.status_code}: {mask_secret(response.text[:300])}")
        try:
            message = response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"The inner-mind server sent no chat completion: {mask_secret(response.text[:300])}") from exc
        reply = str(message.get("content") or "").strip()
        if not reply:
            raise RuntimeError(f"{self.model} answered the inner mind with no text (raise its token limit or lower the effort)")
        return reply


def create_mind_brain(
    config: Config, kind: str, model: Optional[str], effort: Optional[str], url: Optional[str], fast: bool = False
) -> Any:
    if effort is not None and effort not in REASONING_EFFORTS:
        raise ConfigError(f"--mind-effort must be one of {', '.join(REASONING_EFFORTS)}; got {effort!r}")
    if fast and kind != "chatgpt":
        raise ConfigError("--mind-fast only applies to --mind chatgpt (the plan's Fast mode)")
    if kind == "chatgpt":
        if url:
            raise ConfigError("--mind-url only applies to --mind ollama and --mind openai")
        return ChatGPTMind(model, effort, fast)
    if kind == "ollama":
        if effort is not None:
            raise ConfigError("--mind-effort applies to --mind chatgpt and --mind openai (Ollama runs with thinking off)")
        return OllamaMind(config, model, url)
    if kind == "openai":
        return OpenAICompatibleMind(url, model, effort, config.mind_api_key)
    raise ConfigError(f"Unknown inner-mind brain {kind!r}; use one of: {', '.join(MIND_BRAINS)}")
