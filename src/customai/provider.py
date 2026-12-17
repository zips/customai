"""Talk to any OpenAI-compatible chat API: OpenAI, OpenRouter, Groq, Together,
or a local server such as Ollama, LM Studio or llama.cpp. Standard library only."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator


class ProviderError(Exception):
    """The model server could not be reached or refused the request. The message says what to check."""


def _explain(base_url: str, error: Exception) -> str:
    local = "localhost" in base_url or "127.0.0.1" in base_url
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = json.loads(error.read().decode("utf-8", "replace"))
            message = detail.get("error", {}).get("message") if isinstance(detail.get("error"), dict) else detail.get("error")
        except (ValueError, AttributeError):
            message = None
        text = f"the model server answered {error.code}"
        if message:
            text += f": {message}"
        if error.code == 401:
            text += ". Check the API key: set the environment variable named in api_key_env"
        elif error.code == 404:
            text += ". Check base_url and the model name"
        elif error.code == 429:
            text += ". You are being rate limited; wait and try again"
        return text
    reason = getattr(error, "reason", error)
    text = f"could not reach the model server at {base_url} ({reason})"
    if local:
        text += ". Is it running? For Ollama: `ollama serve`, then `ollama pull <model>`"
    return text


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str = "",
    temperature: float = 0.3,
    timeout: float = 120,
) -> Iterator[str]:
    """Yield the answer's text as it streams in."""
    body = json.dumps({"model": model, "messages": messages, "temperature": temperature, "stream": True}).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except (urllib.error.URLError, OSError) as error:
        raise ProviderError(_explain(base_url, error)) from None

    with response:
        kind = response.headers.get("Content-Type", "")
        if "text/event-stream" not in kind:
            # Some servers ignore "stream": answer with the whole reply at once.
            try:
                data = json.loads(response.read().decode("utf-8"))
                yield data["choices"][0]["message"]["content"] or ""
            except (ValueError, KeyError, IndexError, TypeError):
                raise ProviderError("the model server sent a reply customai could not read") from None
            return
        for raw in response:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if isinstance(chunk, dict) and chunk.get("error"):
                error = chunk["error"]
                raise ProviderError(f"the model server reported an error: {error.get('message', error) if isinstance(error, dict) else error}")
            for choice in chunk.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text


def chat(base_url: str, model: str, messages: list[dict[str, str]], api_key: str = "", temperature: float = 0.3) -> str:
    """The whole answer as one string."""
    return "".join(stream_chat(base_url, model, messages, api_key, temperature))
