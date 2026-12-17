"""An assistant: its settings, its knowledge, and how a question becomes a request."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .knowledge import Chunk, KnowledgeBase

CONFIG_NAME = "assistant.json"

DEFAULTS: dict[str, Any] = {
    "description": "",
    "base_url": "http://localhost:11434/v1",
    "api_key_env": "",
    "temperature": 0.3,
    "knowledge": [],
    "starters": [],
    "top_k": 4,
}

REQUIRED = ("name", "instructions", "model")


class ConfigError(Exception):
    """The assistant's settings are missing or wrong. The message says how to fix it."""


@dataclass
class Assistant:
    name: str
    instructions: str
    model: str
    folder: Path
    description: str = ""
    base_url: str = DEFAULTS["base_url"]
    api_key_env: str = ""
    temperature: float = 0.3
    knowledge: list[str] = field(default_factory=list)
    starters: list[str] = field(default_factory=list)
    top_k: int = 4
    kb: KnowledgeBase = field(default_factory=KnowledgeBase, repr=False)

    @property
    def api_key(self) -> str:
        """The key, read from the environment variable named in the settings. Never stored in a file."""
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    def public(self) -> dict[str, Any]:
        """What the chat page may show: nothing secret."""
        return {
            "name": self.name,
            "description": self.description,
            "starters": self.starters,
            "model": self.model,
            "documents": len(self.kb.sources()),
        }

    def build_messages(self, history: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[Chunk]]:
        """The messages to send: instructions, the knowledge that matches the latest question, and the chat so far."""
        question = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        found = self.kb.search(question, self.top_k) if question else []
        system = self.instructions.strip()
        if found:
            excerpts = "\n\n".join(f'<document source="{c.source}">\n{c.text}\n</document>' for c in found)
            system += (
                "\n\nUse the documents below when they help answer the question. "
                "When you use one, name its source in square brackets, like [guide.md]. "
                "If the documents do not contain the answer, say so instead of guessing.\n\n"
                f"<documents>\n{excerpts}\n</documents>"
            )
        return [{"role": "system", "content": system}] + history, found


def load(path: str | os.PathLike = ".") -> Assistant:
    """Load an assistant from a folder holding assistant.json, or from the file itself."""
    target = Path(path)
    file = target / CONFIG_NAME if target.is_dir() else target
    if not file.exists():
        raise ConfigError(f"no {CONFIG_NAME} in {target}. Create one with: customai new <name>")
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigError(f"{file} is not valid JSON: {error}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{file} must hold a JSON object")

    missing = [key for key in REQUIRED if not isinstance(raw.get(key), str) or not raw[key].strip()]
    if missing:
        raise ConfigError(f"{file} needs {', '.join(missing)} (text)")
    if "api_key" in raw:
        raise ConfigError("put the API key in an environment variable and name it in api_key_env, not in the file")
    unknown = sorted(set(raw) - set(REQUIRED) - set(DEFAULTS))
    if unknown:
        raise ConfigError(f"{file} has settings customai does not know: {', '.join(unknown)}")
    settings = {**DEFAULTS, **raw}

    if not isinstance(settings["temperature"], (int, float)) or not 0 <= settings["temperature"] <= 2:
        raise ConfigError("temperature must be a number from 0 to 2")
    if not isinstance(settings["top_k"], int) or isinstance(settings["top_k"], bool) or settings["top_k"] < 0:
        raise ConfigError("top_k must be a whole number, 0 or more")
    for key in ("knowledge", "starters"):
        if not isinstance(settings[key], list) or not all(isinstance(item, str) for item in settings[key]):
            raise ConfigError(f"{key} must be a list of text")
    for key in ("description", "base_url", "api_key_env"):
        if not isinstance(settings[key], str):
            raise ConfigError(f"{key} must be text")
    if not settings["base_url"].startswith(("http://", "https://")):
        raise ConfigError("base_url must start with http:// or https://")

    folder = file.parent.resolve()
    assistant = Assistant(folder=folder, **settings)
    for entry in assistant.knowledge:
        location = (folder / entry).resolve()
        if not location.exists():
            raise ConfigError(f"knowledge path {entry!r} does not exist")
        assistant.kb.add_path(location, folder)
    return assistant


EXAMPLE_INSTRUCTIONS = (
    "You are {name}, a helpful assistant.\n"
    "Answer in plain language and keep answers short unless the user asks for detail.\n"
    "If you are not sure, say so."
)

EXAMPLE_DOC = """# About this assistant

This file is an example of knowledge. Put your own notes, guides, FAQs and
policies in this folder as Markdown or text files, and the assistant will
answer from them.

## Changing the assistant

Edit assistant.json to change its name, its instructions, the model it uses
and where it looks for knowledge.
"""


def scaffold(folder: str | os.PathLike, name: str) -> Path:
    """Create a new assistant folder with settings and an example document."""
    target = Path(folder)
    if (target / CONFIG_NAME).exists():
        raise ConfigError(f"{target / CONFIG_NAME} already exists")
    (target / "knowledge").mkdir(parents=True, exist_ok=True)
    settings = {
        "name": name,
        "description": f"{name}, built with customai",
        "instructions": EXAMPLE_INSTRUCTIONS.format(name=name),
        "model": "llama3.2",
        "base_url": DEFAULTS["base_url"],
        "api_key_env": "",
        "temperature": 0.3,
        "knowledge": ["knowledge"],
        "starters": ["What can you help me with?"],
        "top_k": 4,
    }
    (target / CONFIG_NAME).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    example = target / "knowledge" / "about.md"
    if not example.exists():
        example.write_text(EXAMPLE_DOC, encoding="utf-8")
    return target / CONFIG_NAME
