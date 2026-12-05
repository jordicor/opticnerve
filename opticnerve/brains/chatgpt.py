"""One ChatGPT plan-backed conversation using the streaming Responses API."""

from __future__ import annotations

import base64
import json

import requests

from ..errors import ConfigError
from ..images import image_mime_from_magic
from . import chatgpt_auth as auth


def content_parts(message):
    parts = [{"type": "input_text", "text": message["content"]}]
    for image in message.get("images", []):
        mime = image_mime_from_magic(base64.b64decode(image[:24]))
        if not mime:
            raise ConfigError("A conversation image has an unsupported format.")
        parts.append({"type": "input_image", "image_url": f"data:{mime};base64,{image}"})
    return parts


def response_inputs(messages):
    items = []
    for message in messages:
        if message["role"] == "user":
            items.append({"role": "user", "content": content_parts(message)})
        elif message["role"] == "assistant":
            items.extend(message["response_items"])
        elif message["role"] == "tool":
            output = content_parts(message) if message.get("images") else message["content"]
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": output})
    return items


def completed_output(response):
    """Wait for terminal success before allowing any proposed physical action."""
    data = []
    for line in response.iter_lines():
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            payload = b"\n".join(data)
            data.clear()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            kind = event.get("type")
            result = event.get("response") or {}
            if kind == "response.completed" and result.get("status") == "completed":
                if not isinstance(result.get("output"), list):
                    raise RuntimeError("ChatGPT completed without a valid output list.")
                return result["output"]
            if kind in {"error", "response.failed", "response.incomplete", "response.completed"}:
                error = result.get("error") or event.get("error") or event
                raise auth.provider_error(error.get("code"), str(kind))
    raise RuntimeError("The ChatGPT stream ended before completed inference.")


class ChatGPTConversation:
    def __init__(self, requested_model, vision_mode):
        self.account, token = auth.access()
        catalog = auth.models(token)
        model = next((m for m in catalog if m["slug"] == requested_model), None) if requested_model else catalog[0]
        if model is None:
            raise ConfigError("This model is not available for your ChatGPT plan. Run 'chatgpt models' for available IDs.")
        self.model = model["slug"]
        modalities = model.get("input_modalities")
        has_images = isinstance(modalities, list) and "image" in modalities
        if vision_mode == "on" and isinstance(modalities, list) and not has_images:
            raise ConfigError("This ChatGPT model does not accept image input. Choose another model or use --vision off.")
        enabled = vision_mode == "on" or (vision_mode == "auto" and has_images)
        self.vision = {
            "mode": vision_mode,
            "enabled": enabled,
            "capabilities": modalities,
            "reason": "ChatGPT model catalog" if vision_mode == "auto" else "explicit setting",
        }

    def reply(self, messages, tools):
        _, token = auth.access(self.account)
        payload = {
            "model": self.model,
            "instructions": messages[0]["content"],
            "input": response_inputs(messages),
            "tools": [{"type": "function", **tool["function"], "strict": False} for tool in tools],
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
        }
        with requests.post(
            auth.API + "/responses",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            stream=True,
            timeout=(15, 90),
            allow_redirects=False,
        ) as response:
            auth.check_response(response)
            items = completed_output(response)
        calls, text, seen = [], [], set()
        for item in items:
            if item["type"] == "function_call":
                call_id = item["call_id"]
                arguments = json.loads(item["arguments"])
                if not call_id or call_id in seen or not isinstance(arguments, dict):
                    raise RuntimeError("ChatGPT returned an invalid function call.")
                seen.add(call_id)
                calls.append({"id": call_id, "function": {"name": item["name"], "arguments": arguments}})
            elif item["type"] == "message":
                for part in item["content"]:
                    if part["type"] == "output_text":
                        text.append(part["text"])
                    elif part["type"] == "refusal":
                        text.append(part["refusal"])
        if not calls and not any(t.strip() for t in text):
            raise RuntimeError("ChatGPT returned no reply or function calls.")
        return {"role": "assistant", "content": "\n".join(text), "tool_calls": calls, "response_items": items}


# The plan model that answers web questions for realtime providers without their own search
# (measured 2026-11-19: about 6.5 s with one search, a two-sentence answer).
WEB_SEARCH_MODEL = "gpt-6.2-sol"
WEB_SEARCH_TIMEOUT_SECONDS = 60


def web_answer(question: str, language: str, model: str = WEB_SEARCH_MODEL) -> str:
    """A short spoken answer to ``question`` found on the web by the ChatGPT plan (web_search tool).

    The plan's stream carries the answer in output_item.done events; its response.completed
    has an empty output list once a tool ran, so the items are read from the stream."""
    _, token = auth.access()
    payload = {
        "model": model,
        "instructions": (
            f"Search the web and answer in {language} in one to three short sentences, to be read aloud by a "
            "voice assistant: no links, no markdown, numbers written plainly. Say so when the web has no clear answer."
        ),
        "input": [{"role": "user", "content": [{"type": "input_text", "text": question}]}],
        "tools": [{"type": "web_search"}],
        "store": False,
        "stream": True,
        "reasoning": {"effort": "low"},
    }
    items = []
    with requests.post(
        auth.API + "/responses",
        headers={"Authorization": f"Bearer {token}"},
        json=payload,
        stream=True,
        timeout=WEB_SEARCH_TIMEOUT_SECONDS,
        allow_redirects=False,
    ) as response:
        auth.check_response(response)
        completed = False
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            payload_text = line[5:].strip()
            if payload_text == b"[DONE]":
                break
            event = json.loads(payload_text)
            kind = event.get("type")
            if kind == "response.output_item.done":
                items.append(event.get("item") or {})
            elif kind == "response.completed":
                completed = (event.get("response") or {}).get("status") == "completed"
                break
            elif kind in {"error", "response.failed", "response.incomplete"}:
                error = (event.get("response") or {}).get("error") or event.get("error") or event
                raise auth.provider_error(error.get("code"), str(kind))
    if not completed:
        raise RuntimeError("The ChatGPT web search ended before it completed.")
    text = " ".join(
        part.get("text", "")
        for item in items
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    ).strip()
    if not text:
        raise RuntimeError("The ChatGPT web search gave no answer.")
    return text


def plan_signed_in() -> bool:
    """Whether a ChatGPT plan is signed in, so web_answer can search the web."""
    try:
        auth.access()
    except ConfigError:
        return False
    return True


def plan_searcher(language: str):
    """web_answer bound to ``language`` when a ChatGPT plan is signed in, else None (no web search)."""
    return (lambda question: web_answer(question, language)) if plan_signed_in() else None
