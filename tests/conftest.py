"""Shared fixtures: hermetic sidecar install dir for the whole session."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

# The OpenAI-compatible test provider used for live tests, as a
# models.json custom-provider entry. Supply PI2PY_TEST_API_KEY in the
# environment to run live provider tests.
PROVIDER = {
    "id": "dianxian-note",
    "name": "Diandian Note Prev",
    "baseUrl": os.environ.get("PI2PY_TEST_BASE_URL", "https://note3-prev-api.askdiandian.com/v1"),
    "api": "openai-completions",
    "apiKey": os.environ.get("PI2PY_TEST_API_KEY", ""),
    "compat": {
        "supportsStore": False,
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "maxTokensField": "max_tokens",
    },
    "models": [
        {
            "id": "dots3-note-prev",
            "name": "Dots3 Note Prev",
            "reasoning": True,
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 128000,
            "maxTokens": 16384,
        }
    ],
}


class FakeOpenAI:
    """Scripted OpenAI-compatible chat-completions SSE endpoint.

    ``script(body)`` returns the delta chunks answering one request; every
    request body is kept in ``requests`` for assertions. ``provider()`` is the
    models.json entry pointing at it, with ``fake-model`` as the only model.
    """

    def __init__(self, script: Callable[[dict], list[dict]]) -> None:
        self._script = script
        self.requests: list[dict] = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def provider(self) -> dict:
        host, port = self.server.server_address[:2]
        return {
            "id": "fake",
            "name": "Fake",
            "baseUrl": f"http://{host}:{port}",
            "api": "openai-completions",
            "apiKey": "test-key",
            "models": [
                {
                    "id": "fake-model",
                    "name": "Fake Model",
                    "reasoning": False,
                    "input": ["text"],
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "contextWindow": 128000,
                    "maxTokens": 4096,
                }
            ],
        }

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                fake.requests.append(body)
                payload = (
                    b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in fake._script(body))
                    + b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Handler

    @staticmethod
    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    @classmethod
    def tool_call(cls, call_id: str, name: str, args: dict) -> list[dict]:
        """Chunks for one assistant tool call, with ``args`` as the JSON argument string."""
        function = {"name": name, "arguments": json.dumps(args)}
        return [
            cls.chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"index": 0, "id": call_id, "type": "function", "function": function}
                    ],
                }
            ),
            cls.chunk({}, "tool_calls"),
        ]

    @classmethod
    def text(cls, text: str) -> list[dict]:
        return [cls.chunk({"role": "assistant", "content": text}), cls.chunk({}, "stop")]

    @staticmethod
    def tool_results(body: dict) -> list[str]:
        """The tool-result texts the request carries, in order."""
        return [str(m["content"]) for m in body.get("messages", []) if m.get("role") == "tool"]


@pytest.fixture(scope="session", autouse=True)
def sidecar_env(tmp_path_factory: pytest.TempPathFactory) -> None:
    os.environ["PI2PY_SIDECAR_DIR"] = str(tmp_path_factory.mktemp("sidecar"))


@pytest.fixture(autouse=True)
def _isolate_default_extensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of extension packages installed in the real ~/.pi."""
    monkeypatch.setattr("pi2py.agent.default_extension_paths", list)
