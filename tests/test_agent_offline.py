"""Offline Agent facade tests against a stub process: no sidecar, no network."""

import asyncio
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pi2py.tools import Toolset

import pytest
from pydantic import BaseModel

from pi2py import AgentError, McpServer, SidecarCommandError
from pi2py.agent import Agent, Reply, Usage
from pi2py.model import ModelRegistry, ModelResolutionError, Provider
from pi2py.structured import StructuredOutputError
lazy from pi2py.transport import ProcessHandle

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
        self.bound: dict[str, Toolset] = {}
        self.timeouts: list[float | None] = []
        self.closed = False

    def bind_tools(self, scope: str, tools: Toolset) -> None:
        self.bound[scope] = tools

    async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
        payload = dict(payload or {})
        self.requests.append((command, payload))
        self.timeouts.append(timeout)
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


def _agent(process: ProcessHandle, **kw: Any) -> Agent:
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


def test_agent_rejects_provider_without_base_url() -> None:
    with pytest.raises(ModelResolutionError, match="baseUrl"):
        Agent(model="m", provider={"id": "p", "apiKey": "k"})


async def test_agent_payload_synthesizes_model_entry_for_unlisted_provider() -> None:
    proc = StubProcess(["hi"])
    provider = {k: v for k, v in PROVIDER.items() if k != "models"}
    await Agent(model="m-ghost", provider=provider, process=proc).prompt("x")
    assert proc.requests[0][1]["provider"]["models"] == [{"id": "m-ghost"}]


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


async def test_stream_reports_error_instead_of_hanging(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed sidecar startup surfaces as the stream's error, never a hang."""

    async def no_sidecar(*args: object) -> None:
        raise RuntimeError("sidecar failed to start")

    monkeypatch.setattr("pi2py.agent.shared_process", no_sidecar)
    agent = Agent(model="m-small", provider=PROVIDER)
    stream = agent.stream("x")
    with pytest.raises(RuntimeError, match="sidecar failed to start"):
        async for _ in stream:  # pragma: no branch - fails on the first event
            pass


async def test_stream_error_poisons_output() -> None:
    proc = StubProcess([SidecarCommandError("provider returned status 500: boom")])
    stream = _agent(proc).stream("x")
    with pytest.raises(AgentError, match="500"):
        [e async for e in stream]
    # a drained-but-failed stream re-raises the turn's error, not a fake reply
    with pytest.raises(AgentError, match="500"):
        _ = stream.output
    with pytest.raises(AgentError, match="500"):
        await stream.drain()


async def test_concurrent_prompts_are_serialized_not_dropped() -> None:
    proc = StubProcess(["a", "b"])
    agent = _agent(proc)
    first, second = await asyncio.gather(agent.prompt("one"), agent.prompt("two"))
    assert proc.requests[0][1]["messages"] == []
    # the second turn ran after the first, so it saw the first's transcript
    assert proc.requests[1][1]["messages"] == first.messages
    assert agent.messages == second.messages
    assert [m["content"][0]["text"] for m in second.messages] == ["one", "a", "two", "b"]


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


async def test_structured_retry_audits_one_summary_entry(tmp_path) -> None:
    audit_dir = tmp_path
    proc = StubProcess(['{"total": "high"}', '{"total": 9}'])
    agent = _agent(proc, name="s", audit_dir=audit_dir, structured_retries=1)
    out = await agent.prompt("rate it", output_schema=Score)
    files = sorted(audit_dir.glob("s-*.jsonl"))
    assert len(files) == 1  # one entry for the whole prompt, not per retry
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert entry["input"] == "rate it"
    assert entry["content"] == out.content
    assert entry["usage"]["total_tokens"] == 30  # both attempts' usage


async def test_structured_failure_audits_one_error_entry(tmp_path) -> None:
    proc = StubProcess(["nope", "still nope"])
    agent = _agent(proc, name="bad", audit_dir=tmp_path, structured_retries=1)
    with pytest.raises(StructuredOutputError):
        await agent.prompt("rate it", output_schema=Score)
    files = sorted(tmp_path.glob("bad-*.jsonl"))
    assert len(files) == 1
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert "StructuredOutputError" in entry["error"]
    assert "content" not in entry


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


async def test_continue_run_carries_the_watchdog_timeout() -> None:
    proc = StubProcess(["a"])
    agent = _agent(proc, run_timeout=5.0)
    await agent.continue_run()
    assert proc.requests[0][1]["timeoutSeconds"] == 5.0  # sidecar watchdog fires first
    assert proc.timeouts[0] == 15.0  # transport waits 5 s watchdog + 10 s grace


async def test_stream_cancellation_cancels_underlying_request_and_releases_lock() -> None:
    """Cancelling a streaming consumer must cancel the sidecar request and release _turn_lock."""
    started = asyncio.Event()
    cancelled = False

    class BlockingStreamProcess:
        def bind_tools(self, scope: str, tools: Toolset) -> None:
            pass

        async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
            nonlocal cancelled
            if payload and payload.get("input") == "hang":
                started.set()
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled = True
                    raise
            return {"content": "after", "messages": [], "newMessages": []}

        async def close(self) -> None:
            pass

    agent = _agent(BlockingStreamProcess())

    async def consume() -> None:
        async with asyncio.timeout(0.05):
            async for _ in agent.stream("hang"):
                pass

    with pytest.raises(TimeoutError):
        await consume()
    assert started.is_set()
    assert cancelled
    assert (await asyncio.wait_for(agent.prompt("next"), timeout=1.0)).content == "after"


async def test_stream_async_with_early_break_cancels_turn() -> None:
    """Breaking out of `async with agent.stream(...)` must cancel the turn and release the lock."""
    cancelled = False

    class TwoEventProcess:
        def bind_tools(self, scope: str, tools: Toolset) -> None:
            pass

        async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
            nonlocal cancelled
            if payload and payload.get("input") == "two":
                assert on_event is not None
                on_event(
                    {
                        "kind": "agent",
                        "event": {
                            "type": "message_update",
                            "assistantMessageEvent": {"type": "text_delta", "delta": "a"},
                        },
                    }
                )
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled = True
                    raise
            return {"content": "ok", "messages": [], "newMessages": []}

        async def close(self) -> None:
            pass

    agent = _agent(TwoEventProcess())
    async with agent.stream("two") as stream:
        async for ev in stream:
            assert ev.delta == "a"
            break
    assert cancelled
    assert (await asyncio.wait_for(agent.prompt("after"), timeout=1.0)).content == "ok"


async def test_reset_waits_for_in_flight_prompt_so_messages_stay_cleared() -> None:
    """reset() must acquire _turn_lock so an in-flight prompt cannot overwrite cleared messages."""
    gate = asyncio.Event()
    in_flight = asyncio.Event()

    class GatedProcess:
        def bind_tools(self, scope: str, tools: Toolset) -> None:
            pass

        async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
            if command == "agent.run":
                in_flight.set()
                await gate.wait()
                return {
                    "content": "hi",
                    "messages": [
                        {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}
                    ],
                    "newMessages": [],
                }
            return {"cleared": True}

        async def close(self) -> None:
            pass

    agent = _agent(GatedProcess())
    prompt_task = asyncio.create_task(agent.prompt("hello"))
    await in_flight.wait()
    reset_task = asyncio.create_task(agent.reset())
    await asyncio.sleep(0.02)
    assert not reset_task.done()  # blocked behind _turn_lock
    gate.set()
    await asyncio.gather(prompt_task, reset_task)
    assert agent.messages == []


async def test_structured_retries_hold_turn_lock_across_attempts() -> None:
    """Concurrent prompt() must not interleave between structured-output retry attempts."""
    order: list[str] = []

    class SlowStructuredProcess:
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, scope: str, tools: Toolset) -> None:
            pass

        async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
            assert payload is not None
            self.calls += 1
            text = payload["input"]
            order.append(text)
            await asyncio.sleep(0.02)
            reply = '{"total": "bad"}' if text == "rate" else '{"total": 9}'
            msg = [{"role": "assistant", "content": [{"type": "text", "text": reply}]}]
            return {
                "content": reply,
                "messages": list(payload.get("messages", [])) + msg,
                "newMessages": msg,
            }

        async def close(self) -> None:
            pass

    agent = _agent(SlowStructuredProcess(), structured_retries=1)
    structured_task = asyncio.create_task(agent.prompt("rate", output_schema=Score))
    await asyncio.sleep(0.005)
    other_task = asyncio.create_task(agent.prompt("other"))
    structured_reply, _ = await asyncio.gather(structured_task, other_task)
    assert structured_reply.structured_output == Score(total=9)
    # The retry prompt must immediately follow "rate", before "other".
    assert order[0] == "rate"
    assert "not valid JSON" in order[1]
    assert order[2] == "other"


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
