"""pi extensions: the sidecar loads plugin tool sets and runs their lifecycle.

The end-to-end tests run the real sidecar against a local fake OpenAI
chat-completions SSE endpoint. The fixture extension is a TypeScript package
with a ``pi.extensions`` manifest (the same shape ``@ff-labs/pi-fff`` ships):
turn 1 calls its tool, turn 2 sees the tool result.
"""

import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest

from pi2py import Agent, SidecarCommandError

if TYPE_CHECKING:
    from pathlib import Path

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")

EXTENSION_TS = """
import { Type } from "@sinclair/typebox";

export default function probeExtension(pi) {
  let starts = 0;
  let turns = 0;
  pi.on("session_start", () => { starts += 1; });
  pi.on("before_agent_start", () => { turns += 1; });
  pi.registerTool({
    name: "probe",
    label: "probe",
    description: "Return extension lifecycle state.",
    parameters: Type.Object({ text: Type.String() }),
    async execute(_callId, params, _signal, _onUpdate, ctx) {
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              text: params.text,
              cwd: ctx.cwd,
              starts,
              turns,
            }),
          },
        ],
      };
    },
  });
}
"""


def _provider(port: int) -> dict:
    return {
        "id": "fake",
        "name": "Fake",
        "baseUrl": f"http://127.0.0.1:{port}",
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


class _FakeOpenAI:
    """Turn 1 calls the extension's ``probe`` tool; turn 2 echoes the result."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                fake.requests.append(body)
                chunks = fake._script(body)
                payload = (
                    b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks)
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
    def _script(body: dict) -> list[dict]:
        tool_results = [m["content"] for m in body.get("messages", []) if m.get("role") == "tool"]
        if not tool_results:
            arguments = json.dumps({"text": "hello"})
            return [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_probe",
                                        "type": "function",
                                        "function": {"name": "probe", "arguments": arguments},
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": f"extension answered: {tool_results[0]}",
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]


def _write_extension_package(root: Path) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "package.json").write_text(
        json.dumps(
            {
                "name": "probe-ext",
                "type": "module",
                "pi": {"extensions": ["./src/index.ts"]},
            }
        ),
        encoding="utf-8",
    )
    (root / "src" / "index.ts").write_text(EXTENSION_TS, encoding="utf-8")
    return root


def test_agent_payload_carries_extensions_and_cwd(tmp_path: Path) -> None:
    extension = tmp_path / "ext.ts"
    agent = Agent(model="m", provider={"id": "p"}, extensions=[extension], cwd=tmp_path)
    assert agent._payload["extensions"] == [str(extension)]
    assert agent._payload["cwd"] == str(tmp_path)

    plain = Agent(model="m", provider={"id": "p"})
    assert "extensions" not in plain._payload
    assert "cwd" not in plain._payload


@needs_node
async def test_extension_tool_runs_with_lifecycle_and_cwd(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    project = tmp_path / "project"
    project.mkdir()
    fake = _FakeOpenAI()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = Agent(
            model="fake-model",
            provider=_provider(server.server_address[1]),
            extensions=[package],
            cwd=project,
        )
        out = await agent.prompt("run the probe")
    finally:
        server.shutdown()

    first, second = fake.requests
    tool_names = {t["function"]["name"] for t in first.get("tools", [])}
    assert "probe" in tool_names

    tool_message = next(m for m in second["messages"] if m.get("role") == "tool")
    assert json.loads(tool_message["content"]) == {
        "text": "hello",
        "cwd": str(project),
        "starts": 1,
        "turns": 1,
    }
    assert str(project) in out.content


@needs_node
async def test_missing_extension_fails_before_model_call(tmp_path: Path) -> None:
    fake = _FakeOpenAI()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = Agent(
            model="fake-model",
            provider=_provider(server.server_address[1]),
            extensions=[tmp_path / "missing.ts"],
            cwd=tmp_path,
        )
        with pytest.raises(SidecarCommandError, match=r"missing\.ts"):
            await agent.prompt("hi")
    finally:
        server.shutdown()

    assert fake.requests == []
