"""Minimal client for OpenAI-compatible chat-completions servers (for example vLLM).

Only the standard library is used. Requests are nonstreaming and are never
retried here; callers decide what to do with a failed call.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path

_PROTECTED = {"model", "messages", "temperature", "max_tokens", "stream"}
_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp")


def encode_messages(messages: list) -> list:
    """Convert internal text/image parts to the chat-completions wire format."""
    wire = []
    for message in messages:
        content = []
        for part in message["content"]:
            if part["type"] == "text":
                content.append({"type": "text", "text": part["text"]})
                continue
            path = Path(part["path"])
            mime = mimetypes.guess_type(path.name)[0]
            if mime not in _IMAGE_TYPES:
                raise ValueError(f"Unsupported image type: {path.name}")
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        wire.append({"role": message["role"], "content": content})
    return wire


def build_payload(wire_messages: list, final_instruction: str, config: dict, seed: int | None) -> dict:
    """Assemble one request body from already encoded messages.

    The final instruction is sent as a last user message with plain string content.
    """
    extra = dict(config.get("extra_body", {}))
    if set(extra) & _PROTECTED:
        raise ValueError("extra_body cannot override model, messages, temperature, max_tokens or stream")
    if "seed" in extra:
        raise ValueError("Set seeds on the command line, not in extra_body")
    if seed is not None:
        extra["seed"] = seed
    wire = list(wire_messages) + [{"role": "user", "content": final_instruction}]
    return {"model": config["model"], "messages": wire, "temperature": config["temperature"],
            "max_tokens": config["max_output_tokens"], "stream": False, **extra}


class ApiError(RuntimeError):
    """A request that produced no usable completion."""


class ChatClient:
    def __init__(self, config: dict):
        self.config = config
        self.base_url = config["base_url"].rstrip("/")
        self.timeout = config.get("timeout_seconds", 3600)
        self.key = os.environ.get(config.get("api_key_env", "MMPACT_API_KEY"), "").strip() or "EMPTY"

    def _post(self, url: str, payload: dict | None) -> dict:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers={
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").replace(self.key, "[REDACTED]")
            raise ApiError(f"HTTP {exc.code}: {body[:2000]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
            raise ApiError(f"{type(exc).__name__}: {exc}") from None

    def chat(self, payload: dict) -> dict:
        return self._post(self.base_url + "/chat/completions", payload)

    def count_tokens(self, wire_messages: list) -> int:
        """Input tokens after chat templating and image expansion (vLLM ``/tokenize``)."""
        root = self.base_url.removesuffix("/v1")
        body = self._post(root + "/tokenize", {"model": self.config["model"], "messages": wire_messages,
                                              "add_generation_prompt": True})
        return body["count"]


def terminal_content(body: dict) -> tuple:
    """Return ``(finish_reason, final_content)``; reasoning is never used as content."""
    choices = body.get("choices") if isinstance(body, dict) else None
    if not choices or len(choices) != 1:
        raise ApiError("Expected exactly one completion choice")
    content = choices[0].get("message", {}).get("content")
    if content is not None and not isinstance(content, str):
        raise ApiError("Unsupported final content schema")
    return choices[0].get("finish_reason"), content or ""


def memory_tokens(client: ChatClient, parts: list) -> dict:
    """Token cost of a memory, measured as differences between wrapped requests.

    ``total`` counts the memory text and images, ``text`` the same memory without
    images, and ``image`` their difference. The fixed chat wrapper is subtracted,
    so an empty memory costs zero.
    """
    if not parts:
        return {"text": 0, "image": 0, "total": 0}

    def count(content):
        return client.count_tokens(encode_messages([{"role": "user", "content": content}])
                                   + [{"role": "user", "content": ""}])

    full = count(parts)
    text_only = count([part for part in parts if part["type"] != "image"])
    empty = count([])
    text, image = text_only - empty, full - text_only
    if min(text, image) < 0:
        raise ApiError("Unexpected negative token increment")
    return {"text": text, "image": image, "total": full - empty}
