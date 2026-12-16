"""Offline Agent facade tests against a stub process: no sidecar, no network."""

import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel

from pi2py import AgentError, McpServer, SidecarCommandError
from pi2py.agent import Agent, Reply, Usage
from pi2py.model import ModelRegistry, ModelResolutionError, Provider
from pi2py.structured import StructuredOutputError

PROVIDER = {
    "id": "acme",
    "baseUrl": "https://acme.test/v1",
    "api": "openai-completions",
    "apiKey": "k",
    "models": [{"id": "m-small"}, {"id": "m-big"}],
}
USAGE = {
    "input": 10,
    "output": 5,
    "cacheRead": 2,
    "cacheWrite": 1,
    "totalTokens": 15,
    "cost": {"input": 0.001, "output": 0.002, "cacheRead": 0, "cacheWrite": 0, "total": 0.003},
}


class Score(BaseModel):
    total: int


class StubProcess:
    """Replays canned replies per command and records every request."""

    def __init__(self, replies: list[str | dict[str, Any] | Exception]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
        payload = dict(payload or {})
        self.requests.append((command, payload))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        new = [{"role": "assistant", "content": [{"type": "text", "text": reply}], "usage": USAGE}]
        if command == "agent.run":
            new = [{"role": "user", "content": [{"type": "text", "text": payload["input"]}]}, *new]
        if on_event is not None:
            on_event(
                {
                    "kind": "agent",
                    "event": {
                        "type": "message_update",
                        "assistantMessageEvent": {"type": "text_delta", "delta": reply},
                    },
                }
            )
        return {
            "content": reply,
            "messages": list(payload.get("messages", [])) + new,
            "newMessages": new,
        }

    async def close(self) -> None:
        self.closed = True


def _agent(process: StubProcess, **kw: Any) -> Agent:
    kw.setdefault("provider", PROVIDER)
    return Agent(model="m-small", process=process, **kw)


# --- construction -----------------------------------------------------------


async def test_agent_with_inline_provider_builds_sidecar_payload() -> None:
    proc = StubProcess(["hi"])
    await _agent(proc).prompt("hello")
    command, payload = proc.requests[0]
    assert command == "agent.run"
    assert payload["model"] == "m-small"
    assert payload["provider"]["apiKey"] == "k"
    assert payload["messages"] == []  # a fresh agent replays nothing


async def test_agent_resolves_bare_model_through_registry() -> None:
    proc = StubProcess(["hi"])
    await Agent(model="m-big", registry=ModelRegistry({"acme": PROVIDER}), process=proc).prompt("x")
    assert proc.requests[0][1]["provider"]["id"] == "acme"


def test_agent_rejects_unknown_model() -> None:
    with pytest.raises(ModelResolutionError, match="m-small"):
        Agent(model="nope", provider=PROVIDER)


# --- prompt / usage ------------------------------------------------------------


async def test_prompt_returns_typed_usage_and_output() -> None:
    out = await _agent(StubProcess(["hi"])).prompt("hello")
    assert isinstance(out, Reply)
    assert out.content == "hi"
    assert out.usage == Usage(
        input_tokens=10,
        output_tokens=5,
        cache_read_tokens=2,
        cache_write_tokens=1,
        total_tokens=15,
        cost=0.003,
    )
    assert out.structured_output is None
    assert len(out.new_messages) == 2  # the user turn and the assistant reply


async def test_prompt_failure_is_an_agent_error_with_status_code() -> None:
    proc = StubProcess([SidecarCommandError("provider returned status 429: slow down")])
    with pytest.raises(SidecarCommandError, match="429") as info:
        await _agent(proc).prompt("x")
    assert isinstance(info.value, AgentError)
    assert info.value.status_code == 429


async def test_prompt_sends_the_conversation_and_keeps_the_reply() -> None:
    proc = StubProcess(["a", "b"])
    agent = _agent(proc)
    first = await agent.prompt("one")
    second = await agent.prompt("two")
    ids = {p["sessionId"] for _, p in proc.requests}
    assert len(ids) == 1  # one agent, one sidecar identity
    assert proc.requests[0][1]["messages"] == []
    assert proc.requests[1][1]["messages"] == first.messages
    assert agent.messages == second.messages
    assert [m["content"][0]["text"] for m in second.messages] == ["one", "a", "two", "b"]
    assert len(second.new_messages) == 2  # usage stays per turn


async def test_stream_yields_events_then_exposes_output() -> None:
    proc = StubProcess(["hi"])
    stream = _agent(proc).stream("x")
    with pytest.raises(RuntimeError, match="exhaust"):
        _ = stream.output
    types = [e.type async for e in stream]
    assert types == ["message_update"]
    assert stream.output.content == "hi"
    assert len(stream.output.events) == 1
    assert proc.requests[0][1]["stream"] is True


# --- structured output ------------------------------------------------------


async def test_structured_output_retries_with_the_validation_error() -> None:
    proc = StubProcess(['{"total": "high"}', '```json\n{"total": 9}\n```'])
    out = await _agent(proc).prompt("rate it", output_schema=Score)
    assert out.structured_output == Score(total=9)
    assert len(proc.requests) == 2
    assert "total" in proc.requests[1][1]["input"]  # the error was fed back
    assert proc.requests[1][1]["messages"] == out.messages[:2]  # after its failed reply
    assert proc.requests[0][1]["instructions"].endswith(
        "no code fences.\n" + json.dumps(Score.model_json_schema())
    )


async def test_structured_output_gives_up_after_retries() -> None:
    proc = StubProcess(["nope", "still nope", "nope again"])
    with pytest.raises(StructuredOutputError):
        await _agent(proc).prompt("rate it", output_schema=Score)
    assert len(proc.requests) == 3


# --- steer / continue / reset -------------------------------------------------


async def test_steer_continue_and_reset_target_this_agent() -> None:
    proc = StubProcess(["a", "steered", "steered", "b", {"dropped": True}])
    agent = _agent(proc)
    await agent.prompt("first")
    await agent.steer("gentler")
    await agent.steer("later", follow_up=True)
    assert (await agent.continue_run()).content == "b"
    await agent.reset()
    session_id = proc.requests[0][1]["sessionId"]
    assert [(c, p["sessionId"]) for c, p in proc.requests] == [
        ("agent.run", session_id),
        ("agent.steer", session_id),
        ("agent.steer", session_id),
        ("agent.continue", session_id),
        ("session.clear", session_id),
    ]
    assert proc.requests[2][1]["followUp"] is True
    assert proc.requests[3][1] == {"sessionId": session_id}
    assert agent.messages == []


# --- misc -------------------------------------------------------------------


def test_usage_sums_across_tool_turns_and_ignores_junk() -> None:
    messages: list[dict[str, Any]] = [
        {"usage": {"input": 1, "output": 2, "totalTokens": 3, "cost": {"total": 0.5}}},
        {"usage": {"input": 4, "output": 5, "totalTokens": 9, "cost": {"total": 0.25}}},
        {"usage": "garbage"},
    ]
    u = Usage.from_messages(messages)
    assert u is not None
    assert u.input_tokens == 5
    assert u.cost == 0.75
    assert Usage.from_messages([{"role": "user"}]) is None


async def test_mcp_and_thinking_level_go_into_payload() -> None:
    proc = StubProcess(["hi"])
    await _agent(proc, mcp_servers=[McpServer(command="x")], thinking_level="high").prompt("x")
    p = proc.requests[0][1]
    assert p["thinkingLevel"] == "high"
    assert p["mcpServers"][0]["command"] == "x"


def test_provider_payload_is_a_plain_dict_for_the_transport() -> None:
    assert isinstance(Provider.model_validate(PROVIDER).payload(), Mapping)
