"""Offline Agent facade tests against a stub process: no sidecar, no network."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel

from pi2py import McpServer, SidecarCommandError
from pi2py.agent import Agent, RunEvent, RunOutput, Session, Usage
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

    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def request(self, command, payload=None, *, timeout=None, on_event=None):
        self.requests.append((command, dict(payload or {})))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        new = [{"role": "assistant", "content": [{"type": "text", "text": reply}], "usage": USAGE}]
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
        return {"content": reply, "messages": new, "newMessages": new}

    def close(self) -> None:
        self.closed = True


def _agent(process: StubProcess, **kw: Any) -> Agent:
    kw.setdefault("provider", PROVIDER)
    return Agent(model="m-small", process=process, **kw)


# --- construction -----------------------------------------------------------


def test_agent_with_inline_provider_builds_sidecar_payload() -> None:
    proc = StubProcess(["hi"])
    _agent(proc).run("hello")
    command, payload = proc.requests[0]
    assert command == "agent.run"
    assert payload["model"] == "m-small"
    assert payload["provider"]["apiKey"] == "k"
    assert "sessionId" not in payload
    assert "persistSession" not in payload


def test_agent_resolves_bare_model_through_registry() -> None:
    proc = StubProcess(["hi"])
    Agent(model="m-big", registry=ModelRegistry({"acme": PROVIDER}), process=proc).run("x")
    assert proc.requests[0][1]["provider"]["id"] == "acme"


def test_agent_rejects_unknown_model_and_persist_session() -> None:
    with pytest.raises(ModelResolutionError, match="m-small"):
        Agent(model="nope", provider=PROVIDER)
    with pytest.raises(TypeError):
        Agent(model="m-small", provider=PROVIDER, persist_session=True)  # type: ignore[call-arg]


# --- run / usage ------------------------------------------------------------


def test_run_returns_typed_usage_and_output() -> None:
    out = _agent(StubProcess(["hi"])).run("hello")
    assert isinstance(out, RunOutput)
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
    assert len(out.new_messages) == 1


def test_run_failure_is_a_run_error_with_status_code() -> None:
    proc = StubProcess([SidecarCommandError("provider returned status 429: slow down")])
    with pytest.raises(SidecarCommandError, match="429") as info:
        _agent(proc).run("x")
    assert type(info.value).__name__ == "RunError"
    assert info.value.status_code == 429  # type: ignore[attr-defined]


def test_run_stream_true_is_deprecated_but_streams() -> None:
    proc = StubProcess(["hi"])
    with pytest.warns(DeprecationWarning, match="stream"):
        events = list(_agent(proc).run("x", stream=True))  # type: ignore[arg-type, call-overload]
    assert all(isinstance(e, RunEvent) for e in events)


def test_stream_yields_events_then_exposes_output() -> None:
    proc = StubProcess(["hi"])
    stream = _agent(proc).stream("x")
    with pytest.raises(RuntimeError, match="exhaust"):
        _ = stream.output
    types = [e.type for e in stream]
    assert types == ["message_update"]
    assert stream.output.content == "hi"
    assert len(stream.output.events) == 1
    assert proc.requests[0][1]["stream"] is True


# --- structured output ------------------------------------------------------


def test_structured_output_retries_with_the_validation_error() -> None:
    proc = StubProcess(['{"total": "high"}', '```json\n{"total": 9}\n```'])
    out = _agent(proc).run("rate it", output_schema=Score)
    assert out.structured_output == Score(total=9)
    assert len(proc.requests) == 2
    assert "total" in proc.requests[1][1]["input"]  # the error was fed back
    assert proc.requests[0][1]["instructions"].endswith(
        "no code fences.\n" + json.dumps(Score.model_json_schema())
    )


def test_structured_output_gives_up_after_retries() -> None:
    proc = StubProcess(["nope", "still nope", "nope again"])
    with pytest.raises(StructuredOutputError):
        _agent(proc).run("rate it", output_schema=Score)
    assert len(proc.requests) == 3


# --- sessions ---------------------------------------------------------------


def test_session_is_resident_and_cleared_on_exit() -> None:
    proc = StubProcess(["a", "b", "x", {"dropped": True}, "again"])
    agent = _agent(proc)
    with agent.session("s1") as s:
        assert isinstance(s, Session)
        s.run("first")
        list(s.stream("second"))
        s.steer("gentler")
    payloads = [p for _, p in proc.requests]
    assert all(p["sessionId"] == "s1" for p in payloads[:3])
    assert payloads[0]["persistSession"] is True
    assert payloads[1]["stream"] is True
    assert proc.requests[2][0] == "agent.steer"
    assert proc.requests[3][0] == "session.clear"
    # a plain run after the session is detached again
    agent.run("again")
    assert "sessionId" not in proc.requests[4][1]


def test_session_continue_and_clear_return_values() -> None:
    proc = StubProcess(["b", {"dropped": False}])
    agent = _agent(proc)
    s = agent.session("s1")
    assert s.continue_().content == "b"
    assert s.clear() is False
    assert proc.requests[0][0] == "agent.continue"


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


def test_mcp_and_thinking_level_go_into_payload() -> None:
    proc = StubProcess(["hi"])
    _agent(proc, mcp_servers=[McpServer(command="x")], thinking_level="high").run("x")
    p = proc.requests[0][1]
    assert p["thinkingLevel"] == "high"
    assert p["mcpServers"][0]["command"] == "x"


def test_provider_payload_is_a_plain_dict_for_the_transport() -> None:
    assert isinstance(Provider.model_validate(PROVIDER).payload(), Mapping)
