"""A small local web server for chatting with an assistant in the browser."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Callable, Iterator

from . import provider
from .assistant import Assistant

MAX_BODY = 1_000_000
MAX_MESSAGES = 200

StreamFn = Callable[..., Iterator[str]]


def clean_history(value: object) -> list[dict[str, str]]:
    """Accept only a list of user and assistant messages with text content."""
    if not isinstance(value, list) or not value or len(value) > MAX_MESSAGES:
        raise ValueError("messages must be a list of 1 to 200 messages")
    history = []
    for item in value:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant") or not isinstance(item.get("content"), str):
            raise ValueError("each message needs a role of user or assistant and text content")
        history.append({"role": item["role"], "content": item["content"]})
    if history[-1]["role"] != "user":
        raise ValueError("the last message must be from the user")
    return history


def make_handler(assistant: Assistant, stream: StreamFn = provider.stream_chat) -> type[BaseHTTPRequestHandler]:
    page = resources.files("customai").joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "customai"

        def log_message(self, format: str, *args: object) -> None:  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: object) -> None:
            self._send(status, json.dumps(value).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/assistant":
                self._json(200, assistant.public())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self._json(404, {"error": "not found"})
                return
            # Browsers send this header on cross-site requests; only accept the page we served.
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self._json(403, {"error": "requests from other sites are not allowed"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "request too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                self._json(400, {"error": "the request body is not JSON"})
                return
            if not isinstance(body, dict):
                self._json(400, {"error": 'send JSON like {"messages": [...]}'})
                return
            try:
                history = clean_history(body.get("messages"))
            except ValueError as error:
                self._json(400, {"error": str(error)})
                return

            messages, sources = assistant.build_messages(history)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def event(value: dict) -> None:
                self.wfile.write(f"data: {json.dumps(value)}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                event({"type": "sources", "sources": sorted({c.source for c in sources})})
                for text in stream(assistant.base_url, assistant.model, messages, assistant.api_key, assistant.temperature):
                    event({"type": "delta", "text": text})
                event({"type": "done"})
            except provider.ProviderError as error:
                event({"type": "error", "message": str(error)})
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser went away

    return Handler


def serve(assistant: Assistant, host: str = "127.0.0.1", port: int = 8000, stream: StreamFn = provider.stream_chat) -> ThreadingHTTPServer:
    """Create the server. Call serve_forever() on the result to run it."""
    server = ThreadingHTTPServer((host, port), make_handler(assistant, stream))
    server.daemon_threads = True
    return server
