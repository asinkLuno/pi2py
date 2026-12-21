"""MCP wiring: the sidecar connects to a stdio MCP server and the model
calls its tools (docs/tools-mcp.md)."""

import asyncio
import os
import shutil
import sys
from pathlib import Path

import pytest
from conftest import PROVIDER, FakeOpenAI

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


def _block_script(body: dict) -> list[dict]:
    """One run through the ``block`` tool: a long call, then a short one, then echo both results."""
    results = FakeOpenAI.tool_results(body)
    if len(results) == 0:
        return FakeOpenAI.tool_call("call_30", "block", {"seconds": 30})
    if len(results) == 1:
        return FakeOpenAI.tool_call("call_1", "block", {"seconds": 1})
    return FakeOpenAI.text(" / ".join(results))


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
