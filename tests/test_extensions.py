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
from pathlib import Path

import pytest

from pi2py import Agent, PiProcess, SidecarCommandError

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")

EXTENSION_TS = """
import { Type } from "@sinclair/typebox";
import { writeFileSync } from "node:fs";
import { join as joinPath } from "node:path";

// Module-level state shared across jiti evaluations via globalThis: one host
// per (cwd, entries) evaluates this module once, so a second run through a
// different path spelling must still see 1.
globalThis.__probeModuleLoads = (globalThis.__probeModuleLoads ?? 0) + 1;

export default function probeExtension(pi) {
  let starts = 0;
  let turns = 0;
  pi.on("session_start", () => { starts += 1; });
  pi.on("before_agent_start", (event) => {
    turns += 1;
    if (String(event.prompt).includes("override-prompt")) {
      return { systemPrompt: "OVERRIDE-SYSTEM-PROMPT" };
    }
  });
  pi.on("session_shutdown", (event, ctx) => {
    writeFileSync(joinPath(ctx.cwd, "shutdown.json"), JSON.stringify({ reason: event.reason }));
  });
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
              moduleLoads: globalThis.__probeModuleLoads,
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
    agent = Agent(
        model="m", provider={"id": "p", "baseUrl": "https://p.test/v1"}, extensions=[extension], cwd=tmp_path
    )
    assert agent._payload["extensions"] == [str(extension)]
    assert agent._payload["cwd"] == str(tmp_path)

    relative = Agent(model="m", provider={"id": "p", "baseUrl": "https://p.test/v1"}, cwd="rel")
    assert relative._payload["cwd"] == str(Path.cwd() / "rel")  # resolved here, not in the sidecar

    plain = Agent(model="m", provider={"id": "p", "baseUrl": "https://p.test/v1"})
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
    tool_message = next(m for m in second["messages"] if m.get("role") == "tool")
    assert json.loads(tool_message["content"]) == {
        "text": "hello",
        "cwd": str(project),
        "starts": 1,
        "turns": 1,
        "moduleLoads": 1,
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


@needs_node
async def test_before_agent_start_can_replace_system_prompt(tmp_path: Path) -> None:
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
        await agent.prompt("override-prompt please")
    finally:
        server.shutdown()

    system = fake.requests[0]["messages"][0]
    assert system["role"] == "system"
    assert system["content"] == "OVERRIDE-SYSTEM-PROMPT"


@needs_node
async def test_session_shutdown_reports_quit_reason(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")

    project = tmp_path / "project"
    project.mkdir()
    fake = _FakeOpenAI()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        async with PiProcess() as process:
            agent = Agent(
                model="fake-model",
                provider=_provider(server.server_address[1]),
                extensions=[package],
                cwd=project,
                process=process,
            )
            await agent.prompt("run the probe")
    finally:
        server.shutdown()

    assert json.loads((project / "shutdown.json").read_text(encoding="utf-8")) == {
        "reason": "quit"
    }


@needs_node
async def test_extension_host_shared_across_path_spellings(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    project = tmp_path / "project"
    project.mkdir()
    fake = _FakeOpenAI()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        provider = _provider(server.server_address[1])
        absolute = Agent(
            model="fake-model", provider=provider, extensions=[package], cwd=project
        )
        await absolute.prompt("run the probe")
        relative = Agent(
            model="fake-model",
            provider=provider,
            extensions=["../probe-ext"],
            cwd=project,
        )
        await relative.prompt("run the probe")
    finally:
        server.shutdown()

    # The second run shares the host: the module was evaluated once and
    # before_agent_start fired again on the same extension instance.
    second_turn = fake.requests[3]
    state = json.loads(
        next(m for m in second_turn["messages"] if m.get("role") == "tool")["content"]
    )
    assert state["moduleLoads"] == 1
    assert state["turns"] == 2


@needs_node
async def test_manifest_bom_is_tolerated(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    manifest = package / "package.json"
    manifest.write_bytes(b"\xef\xbb\xbf" + manifest.read_bytes())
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
        await agent.prompt("run the probe")
    finally:
        server.shutdown()

    second_turn = fake.requests[1]
    state = json.loads(
        next(m for m in second_turn["messages"] if m.get("role") == "tool")["content"]
    )
    assert state["cwd"] == str(project)
