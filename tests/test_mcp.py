"""MCP wiring: the sidecar connects to a stdio MCP server and the model
calls its tools (docs/tools-mcp.md)."""

import os
import shutil
import sys
from pathlib import Path

import pytest
from conftest import PROVIDER

from pi2py import Agent, McpServer, SidecarCommandError

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None and os.environ.get("PI2PY_NODE") is None,
    reason="Node.js not available",
)

TEST_SERVER = McpServer(command=sys.executable, args=[str(Path(__file__).parent / "mcp_server.py")])


def test_bad_server_definition_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="McpServer needs exactly one of"):
        McpServer()  # neither command nor url
    with pytest.raises(ValueError, match="McpServer needs exactly one of"):
        McpServer(command="x", url="http://x")  # both


def test_unreachable_server_fails_before_model_call() -> None:
    with (
        Agent(
            model="dots3-note-prev",
            provider=PROVIDER,
            mcp_servers=[McpServer(command="/nonexistent-mcp-server")],
        ) as agent,
        pytest.raises(SidecarCommandError),
    ):
        agent.run("hi")


@pytest.mark.skipif(
    not os.environ.get("PI2PY_TEST_API_KEY"),
    reason="PI2PY_TEST_API_KEY not set for live provider tests",
)
def test_model_calls_tool() -> None:
    with Agent(model="dots3-note-prev", provider=PROVIDER, mcp_servers=[TEST_SERVER]) as agent:
        result = agent.run("Use the add tool to compute 2 + 3. Reply with just the number.")
        assert result.content.strip() == "5"


@pytest.mark.skipif(
    not os.environ.get("PI2PY_TEST_API_KEY"),
    reason="PI2PY_TEST_API_KEY not set for live provider tests",
)
def test_tool_error_is_visible_to_model() -> None:
    with Agent(model="dots3-note-prev", provider=PROVIDER, mcp_servers=[TEST_SERVER]) as agent:
        result = agent.run("Call the fail tool once, then reply with exactly the text it returned.")
        assert "boom" in result.content.lower()
