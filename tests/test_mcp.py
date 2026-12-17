"""MCP wiring: the sidecar connects to a stdio MCP server and the model
calls its tools (docs/tools-mcp.md)."""

import asyncio
import json
import os
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from conftest import PROVIDER

from pi2py import Agent, McpServer, SidecarCommandError

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")

TEST_SERVER = McpServer(command=sys.executable, args=[str(Path(__file__).parent / "mcp_server.py")])


def test_bad_server_definition_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="McpServer needs exactly one of"):
        McpServer()  # neither command nor url
    with pytest.raises(ValueError, match="McpServer needs exactly one of"):
        McpServer(command="x", url="http://x")  # both


async def test_unreachable_server_fails_before_model_call() -> None:
    agent = Agent(
        model="dots3-note-prev",
        provider=PROVIDER,
        mcp_servers=[McpServer(command="/nonexistent-mcp-server")],
    )
    with pytest.raises(SidecarCommandError):
        await agent.prompt("hi")


class _FakeOpenAI:
    """Scripted chat-completions SSE endpoint driving one run through the
    ``block`` tool: a long call, then a short one, then echo both tool
    results. Every request body is kept for assertions."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    def handler(self) -> type[BaseHTTPRequestHandler]:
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
    def _script(body: dict) -> list[dict]:
        def chunk(delta: dict, finish: str | None = None) -> dict:
            return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        def call(seconds: int) -> list[dict]:
            arguments = json.dumps({"seconds": seconds})
            return [
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"call_{seconds}",
                                "type": "function",
                                "function": {"name": "block", "arguments": arguments},
                            }
                        ]
                    }
                ),
                chunk({}, "tool_calls"),
            ]

        results = [m["content"] for m in body.get("messages", []) if m.get("role") == "tool"]
        if len(results) == 0:
            return call(30)  # far past the timeout, well inside the SDK's default
        if len(results) == 1:
            return call(1)
        text = " / ".join(str(r) for r in results)
        return [chunk({"content": text}), chunk({}, "stop")]


@needs_node
async def test_tool_timeout_cuts_a_slow_call_and_keeps_the_server_usable() -> None:
    """The MCP SDK gives every tool call 60 s; a transcription takes minutes.
    ``tool_timeout`` is this server's limit: a call past it comes back to the
    model as an error, and the server still answers the next call."""
    fake = _FakeOpenAI()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        provider = {
            "id": "fake",
            "name": "Fake",
            "baseUrl": f"http://127.0.0.1:{server.server_address[1]}",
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
        started = time.monotonic()
        agent = Agent(
            model="fake-model",
            provider=provider,
            mcp_servers=[
                McpServer(command=TEST_SERVER.command, args=list(TEST_SERVER.args), tool_timeout=3)
            ],
        )
        out = await agent.prompt("block twice")
        elapsed = time.monotonic() - started
    finally:
        server.shutdown()

    assert len(fake.requests) == 3
    timed_out, slept = out.content.split(" / ")
    assert "timed out" in timed_out.lower()
    assert slept == "slept 1"
    assert elapsed < 15  # cut at ~3 s, not after the tool's 30 s


_HANDSHAKE_FAIL_SERVER = """
import json, os, sys
from pathlib import Path

Path(sys.argv[1]).write_text(str(os.getpid()))

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        reply = {
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {},
                "serverInfo": {"name": "handshake-fail", "version": "1"},
            },
        }
    elif method == "tools/list":
        reply = {
            "jsonrpc": "2.0",
            "id": msg["id"],
            "error": {"code": -32000, "message": "boom tools/list"},
        }
    else:
        continue
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()
"""


@needs_node
async def test_failed_handshake_does_not_leak_the_server_process(tmp_path: Path) -> None:
    """connect() succeeded but listTools() failed: the stdio child must be
    closed (no leaked process), and the error must reach the caller."""
    pid_file = tmp_path / "server.pid"
    script = tmp_path / "handshake_fail_server.py"
    script.write_text(_HANDSHAKE_FAIL_SERVER, encoding="utf-8")

    agent = Agent(
        model="dots3-note-prev",
        provider=PROVIDER,
        mcp_servers=[McpServer(command=sys.executable, args=[str(script), str(pid_file)])],
    )
    with pytest.raises(SidecarCommandError, match="tools/list"):
        await agent.prompt("hi")

    for _ in range(100):
        if pid_file.is_file():
            break
        await asyncio.sleep(0.05)
    assert pid_file.is_file(), "fake server never started"
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break  # exited: the sidecar closed the client instead of leaking it
        await asyncio.sleep(0.05)
    else:
        pytest.fail(f"stdio MCP server (pid {pid}) leaked after a failed handshake")


@pytest.mark.skipif(
    not os.environ.get("PI2PY_TEST_API_KEY"),
    reason="PI2PY_TEST_API_KEY not set for live provider tests",
)
async def test_model_calls_tool() -> None:
    agent = Agent(model="dots3-note-prev", provider=PROVIDER, mcp_servers=[TEST_SERVER])
    result = await agent.prompt("Use the add tool to compute 2 + 3. Reply with just the number.")
    assert result.content.strip() == "5"


@pytest.mark.skipif(
    not os.environ.get("PI2PY_TEST_API_KEY"),
    reason="PI2PY_TEST_API_KEY not set for live provider tests",
)
async def test_tool_error_is_visible_to_model() -> None:
    agent = Agent(model="dots3-note-prev", provider=PROVIDER, mcp_servers=[TEST_SERVER])
    result = await agent.prompt(
        "Call the fail tool once, then reply with exactly the text it returned."
    )
    assert "boom" in result.content.lower()
