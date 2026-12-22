"""Inline tools: plain Python callables handed to the agent, executed here when
the model calls them (docs/tools.md)."""

import json
import os
import shutil

import pytest
from conftest import FakeOpenAI
from pydantic import BaseModel

from pi2py import (
    Agent,
    AgentError,
    ModelResolutionError,
    NodeNotFoundError,
    Pi2pyError,
    PiProcessError,
    Reply,
    SidecarCommandError,
    SidecarInstallError,
    SidecarTimeout,
    StructuredOutputError,
    Tool,
)
from pi2py.harness import HarnessError
from pi2py.tools import Toolset, call_tool, tool_definition

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


async def boom() -> str:
    """Always fails."""
    raise RuntimeError("kaput")


def test_definition_comes_from_the_signature_and_docstring() -> None:
    definition = tool_definition(add)
    assert definition == {
        "name": "add",
        "description": "Add two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    }


def test_unannotated_parameter_is_any_and_defaults_are_optional() -> None:
    def f(x, y: str = "hi") -> None:  # type: ignore[no-untyped-def] — the point of the test
        """Doc."""

    definition = tool_definition(f)
    assert definition["parameters"] == {
        "type": "object",
        "properties": {"x": {}, "y": {"type": "string", "default": "hi"}},
        "required": ["x"],
    }


def test_variadic_tool_is_rejected() -> None:
    def f(*args: int) -> None:
        """Doc."""

    with pytest.raises(TypeError, match="variadic"):
        tool_definition(f)


def test_run_payload_declares_tools_and_max_tokens() -> None:
    agent = Agent(
        model="m-small",
        provider={"id": "acme", "baseUrl": "https://acme.test"},
        tools=[add],
        max_tokens=777,
    )
    payload = agent._payload
    assert payload["tools"] == [tool_definition(add)]
    assert payload["maxTokens"] == 777


def test_max_tokens_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        Agent(
            model="m-small", provider={"id": "acme", "baseUrl": "https://acme.test"}, max_tokens=0
        )


def _echo_script(body: dict) -> list[dict]:
    """Turn 1: call add(2, 3). Turn 2: call boom. Turn 3: echo both tool results."""
    results = FakeOpenAI.tool_results(body)
    if len(results) == 0:
        return FakeOpenAI.tool_call("call_1", "add", {"a": 2, "b": 3})
    if len(results) == 1:
        return FakeOpenAI.tool_call("call_2", "boom", {})
    return FakeOpenAI.text(" | ".join(results))


@needs_node
async def test_model_calls_python_tools_and_sees_results_and_errors() -> None:
    fake = FakeOpenAI(_echo_script)
    try:
        agent = Agent(
            model="fake-model", provider=fake.provider(), tools=[add, boom], max_tokens=777
        )
        out = await agent.prompt("use the tools")
    finally:
        fake.close()

    assert out.content == "5 | RuntimeError: kaput"
    # the tool list and the token cap reach the provider; the tool call carries
    # the validated arguments
    first = fake.requests[0]
    assert [t["function"]["name"] for t in first["tools"]] == ["add", "boom"]
    assert first["max_completion_tokens"] == 777
    assistant = next(m for m in fake.requests[1]["messages"] if m["role"] == "assistant")
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"a": 2, "b": 3}


async def test_call_tool_validates_and_coerces_arguments() -> None:
    class Item(BaseModel):
        name: str
        count: int

    def submit(item: Item) -> str:
        """Submit one item."""
        return f"{item.name}:{item.count}"

    ok = await call_tool(submit, {"item": {"name": "apple", "count": "3"}})
    assert ok == {"content": [{"type": "text", "text": "apple:3"}]}

    bad = await call_tool(submit, {"item": {"name": "apple", "count": "nope"}})
    assert bad["isError"] is True
    assert "ValidationError" in bad["content"][0]["text"]

    extra = await call_tool(submit, {"item": {"name": "a", "count": 1}, "unknown": 1})
    assert extra["isError"] is True
    assert "ValidationError" in extra["content"][0]["text"]


def test_toolset_rejects_duplicate_names() -> None:
    def dup() -> str:
        return "a"

    def dup_other() -> str:
        return "b"

    dup_other.__name__ = "dup"
    with pytest.raises(ValueError, match="duplicate tool name"):
        Toolset([dup, dup_other])


def test_error_hierarchy_and_retryable_flags() -> None:
    assert Tool is not None
    for cls in (
        NodeNotFoundError,
        SidecarInstallError,
        PiProcessError,
        SidecarCommandError,
        SidecarTimeout,
        AgentError,
        ModelResolutionError,
        StructuredOutputError,
        HarnessError,
    ):
        assert issubclass(cls, Pi2pyError)

    assert PiProcessError("died").retryable is True
    assert SidecarTimeout("slow").retryable is True
    assert SidecarCommandError("bad").retryable is False
    assert AgentError("HTTP 429 rate limit").retryable is True
    assert AgentError("HTTP 503 upstream").retryable is True
    assert AgentError("socket hang up").retryable is True
    assert AgentError("HTTP 400 invalid request").retryable is False
    assert AgentError("content policy violation").retryable is False

    with pytest.raises(ModelResolutionError):
        Agent(
            model="m",
            provider={"id": "p", "baseUrl": "https://x.test", "apiKey": "${NO_SUCH_VAR_PI2PY}"},
        )


def test_non_reasoning_model_drops_thinking_level_and_reply_counts_tool_calls() -> None:
    agent = Agent(
        model="plain",
        provider={
            "id": "acme",
            "baseUrl": "https://acme.test",
            "models": [{"id": "plain", "reasoning": False}],
        },
        thinking_level="high",
    )
    assert "thinkingLevel" not in agent._payload

    reply = Reply(
        content="done",
        new_messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "toolCall", "name": "a"},
                    {"type": "toolCall", "name": "b"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        ],
    )
    assert reply.tool_calls == 2
