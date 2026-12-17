"""A fake OpenAI-compatible model server, so the tests need no network and no API key."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class FakeModel:
    def __init__(self):
        self.requests = []
        self.mode = "stream"  # stream, whole, status, broken
        self.status = 401
        self.reply = ["Hello", ", ", "world."]


@pytest.fixture
def fake_model():
    model = FakeModel()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model.requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
            if model.mode == "status":
                data = json.dumps({"error": {"message": "Incorrect API key provided"}}).encode()
                self.send_response(model.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if model.mode == "whole":
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "".join(model.reply)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n')
            for piece in model.reply:
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
            if model.mode == "broken":
                self.wfile.write(b'data: {"error": {"message": "model overloaded"}}\n\n')
            self.wfile.write(b": keep-alive\n\ndata: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    model.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield model
    server.shutdown()
    server.server_close()


@pytest.fixture
def assistant_dir(tmp_path, fake_model):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "billing.md").write_text(
        "# Billing\n\nInvoices are sent on the first day of each month.\n\nRefunds take five business days.", encoding="utf-8"
    )
    (tmp_path / "docs" / "security.md").write_text(
        "# Security\n\nReset your password from Settings, then Security.\n\nTwo-factor sign-in is required for admins.", encoding="utf-8"
    )
    (tmp_path / "docs" / "logo.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "docs" / ".draft.md").write_text("secret draft", encoding="utf-8")
    config = {
        "name": "Acme Helper",
        "description": "Answers questions about Acme",
        "instructions": "You answer questions about Acme Cloud.",
        "model": "test-model",
        "base_url": fake_model.url,
        "api_key_env": "CUSTOMAI_TEST_KEY",
        "knowledge": ["docs"],
        "starters": ["How do refunds work?"],
        "top_k": 2,
    }
    (tmp_path / "assistant.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path
