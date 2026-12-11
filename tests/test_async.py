"""Async transport + agent facade tests.

Transport tests run the real sidecar (same fixture setup as
test_transport.py). Agent facade tests use a fake
:class:`~pi2py.async_transport.AsyncPiProcess` and only check the payload
plumbing added with resident sessions, run timeouts, and MCP tool prefixes —
the live-provider behavior is covered by the sync twin's tests.
"""

import asyncio
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from pi2py import (
    Agent,
    AsyncAgent,
    AsyncPiProcess,
    McpServer,
    RunOutput,
    SidecarTimeout,
)
from pi2py.transport import Record

pytestmark_transport = pytest.mark.skipif(
    shutil.which("node") is None and os.environ.get("PI2PY_NODE") is None,
    reason="Node.js not available",
)


# ---------------------------------------------------------------------------
# Transport (real sidecar)


@pytest.mark.parametrize(
    ("command", "payload", "check"),
    [
        ("ping", {}, lambda d: d["pong"] is True),
        ("echo", {"payload": {"a": [1, 2, 3]}}, lambda d: d["echo"] == {"a": [1, 2, 3]}),
        ("sleep", {"ms": 30}, lambda d: d["slept"] == 30),
    ],
)
def test_async_roundtrip(
    command: str,
    payload: dict,
    check: Any,
) -> None:
    async def main() -> None:
        async with AsyncPiProcess() as process:
            assert check(await process.request(command, payload))

    asyncio.run(main())


def test_async_timeout_recovers() -> None:
    """A timed-out sleep is aborted out-of-band; the protocol survives."""

    async def main() -> None:
        async with AsyncPiProcess() as process:
            with pytest.raises(SidecarTimeout):
                await process.request("sleep", {"ms": 4000}, timeout=0.5)
            # the abort must not poison later requests on the same process
            assert (await process.request("ping"))["pong"] is True

    asyncio.run(main())


def test_async_concurrent_sleeps() -> None:
    async def main() -> None:
        async with AsyncPiProcess() as process:
            started = time.monotonic()
            await asyncio.gather(*(process.request("sleep", {"ms": 400}) for _ in range(3)))
            elapsed = time.monotonic() - started
            # 3×400ms serial would be ~1.2s; concurrent should stay well under
            assert elapsed < 1.0, f"concurrent sleeps took {elapsed:.2f}s"

    asyncio.run(main())


def test_async_event_forwarding() -> None:
    async def main() -> None:
        events: list[dict] = []
        async with AsyncPiProcess(on_event=events.append) as process:
            data = await process.request("emit-test-event", {"n": 7})
            assert data["emitted"] is True
            assert events[0]["n"] == 7

    asyncio.run(main())


def test_async_close_kills_process() -> None:
    async def main() -> None:
        process = AsyncPiProcess()
        await process.start()
        assert process.alive
        await process.close()
        assert not process.alive

    asyncio.run(main())


# ---------------------------------------------------------------------------
# Agent facade (fake process)


class FakeAsyncProcess:
    """Captures requests; replays a canned agent.run response."""

    def __init__(self, response: dict | None = None, events: list[dict] | None = None):
        self.calls: list[tuple[str, dict[str, object], float | None]] = []
        self._response = response or {"content": "ok"}
        self._events = events or []
        self.alive = True

    async def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,  # noqa: ASYNC109
        on_event: Any = None,
    ) -> Record:
        self.calls.append((command, dict(payload or {}), timeout))
        if on_event is not None:
            for event in self._events:
                on_event({"kind": "agent", "event": event})
        return self._response

    async def close(self) -> None:
        self.alive = False


def test_async_agent_payload_defaults() -> None:
    agent = AsyncAgent(model="m", provider={"id": "p"}, process=FakeAsyncProcess())

    async def main() -> None:
        await agent.run("hi")

    asyncio.run(main())
    proc = agent._process
    assert isinstance(proc, FakeAsyncProcess)
    command, payload, timeout = proc.calls[0]
    assert command == "agent.run"
    assert payload["input"] == "hi"
    # opt-in features must not leak into the payload when unset
    assert "persistSession" not in payload
    assert "timeoutSeconds" not in payload
    assert timeout is None


def test_async_agent_session_and_timeout_payload() -> None:
    agent = AsyncAgent(
        model="m",
        provider={"id": "p"},
        session_id="s1",
        persist_session=True,
        run_timeout=12.0,
        mcp_servers=[
            McpServer(command="git-mcp", tool_prefix="git"),
        ],
        process=FakeAsyncProcess(),
    )

    async def main() -> None:
        await agent.run("hi")

    asyncio.run(main())
    proc = agent._process
    assert isinstance(proc, FakeAsyncProcess)
    _, payload, timeout = proc.calls[0]
    assert payload["sessionId"] == "s1"
    assert payload["persistSession"] is True
    assert payload["timeoutSeconds"] == 12.0
    mcp_servers = payload["mcpServers"]
    assert isinstance(mcp_servers, list)
    assert mcp_servers[0]["toolPrefix"] == "git"
    # transport budget = watchdog + grace, so the watchdog fires first
    assert timeout == pytest.approx(12.0 + 10.0)


def test_async_agent_validates_arguments() -> None:
    with pytest.raises(ValueError, match="persist_session"):
        AsyncAgent(model="m", provider={"id": "p"}, persist_session=True)
    with pytest.raises(ValueError, match="run_timeout"):
        AsyncAgent(model="m", provider={"id": "p"}, run_timeout=0)


def test_async_agent_clear_session() -> None:
    agent = AsyncAgent(model="m", provider={"id": "p"}, process=FakeAsyncProcess())
    assert asyncio.run(agent.clear_session()) is False  # no session_id

    dropped = FakeAsyncProcess({"cleared": True, "dropped": True})
    agent = AsyncAgent(
        model="m",
        provider={"id": "p"},
        session_id="s1",
        persist_session=True,
        process=dropped,
    )
    assert asyncio.run(agent.clear_session()) is True
    command, payload, _ = dropped.calls[0]
    assert command == "session.clear"
    assert payload == {"sessionId": "s1"}

    kept = FakeAsyncProcess({"cleared": True, "dropped": False})
    agent = AsyncAgent(
        model="m",
        provider={"id": "p"},
        session_id="s2",
        persist_session=True,
        process=kept,
    )
    assert asyncio.run(agent.clear_session()) is False


def test_async_agent_run_skill_injects_for_one_run_only(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("---\nname: s\n---\n\nSkill body.", encoding="utf-8")
    fake = FakeAsyncProcess()
    agent = AsyncAgent(model="m", provider={"id": "p"}, instructions="Base.", process=fake)

    async def main() -> None:
        assert (await agent.run_skill(tmp_path, "the args")).content == "ok"
        await agent.run("plain")

    asyncio.run(main())
    assert fake.calls[0][1]["instructions"] == "Base.\n\nSkill body."
    assert fake.calls[0][1]["input"] == "the args"
    assert fake.calls[1][1]["instructions"] == "Base."


def test_async_agent_streams_events_and_new_messages() -> None:
    fake = FakeAsyncProcess(
        response={
            "content": "hello",
            "messages": [{"role": "user"}, {"role": "assistant"}],
            "newMessages": [{"role": "assistant"}],
        },
        events=[{"type": "agent_start"}, {"type": "message_update", "delta": "he"}],
    )
    agent = AsyncAgent(model="m", provider={"id": "p"}, process=fake)

    async def collect() -> list:
        return [e async for e in agent.run("hi", stream=True)]

    events = asyncio.run(collect())
    assert [e.type for e in events] == ["agent_start", "message_update"]
    # streaming requests tag the payload and install an event callback
    _, payload, _ = fake.calls[0]
    assert payload["stream"] is True


def test_async_agent_output_fields() -> None:
    fake = FakeAsyncProcess(
        response={
            "content": "hi there",
            "messages": [{"role": "user"}, {"role": "assistant"}],
            "newMessages": [{"role": "assistant"}],
        }
    )
    agent = AsyncAgent(model="m", provider={"id": "p"}, process=fake)

    async def main() -> RunOutput:
        return await agent.run("hi")

    result = asyncio.run(main())
    assert result.content == "hi there"
    assert len(result.messages) == 2
    assert result.new_messages == [{"role": "assistant"}]
    assert result.elapsed_ms >= 0


# ---------------------------------------------------------------------------
# Sync/async parity (the shared payload contract)


def test_sync_agent_matches_async_payload() -> None:
    """Agent and AsyncAgent must speak the same agent.run payload."""

    class FakeSyncProcess:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict, float | None]] = []

        def request(
            self,
            command: str,
            payload: Mapping[str, object] | None = None,
            *,
            timeout: float | None = None,
            on_event: object = None,
        ) -> Record:
            self.calls.append((command, dict(payload or {}), timeout))
            return {"content": "ok"}

        def close(self) -> None: ...

    sync_fake = FakeSyncProcess()
    sync_agent = Agent(
        model="m",
        provider={"id": "p"},
        session_id="s1",
        persist_session=True,
        run_timeout=5.0,
        process=sync_fake,
    )
    sync_agent.run("hi")

    async_fake = FakeAsyncProcess()
    async_agent = AsyncAgent(
        model="m",
        provider={"id": "p"},
        session_id="s1",
        persist_session=True,
        run_timeout=5.0,
        process=async_fake,
    )
    asyncio.run(async_agent.run("hi"))

    _, sync_payload, sync_timeout = sync_fake.calls[0]
    _, async_payload, async_timeout = async_fake.calls[0]
    assert sync_payload == async_payload
    assert sync_timeout == async_timeout


def test_async_agent_steer_and_continue_require_resident_session() -> None:
    agent = AsyncAgent(model="m", provider={"id": "p"})

    async def main() -> None:
        await agent.steer("mid-run guidance")

    with pytest.raises(ValueError, match="persist_session"):
        asyncio.run(main())


def test_async_agent_steer_and_continue_payloads() -> None:
    proc = FakeAsyncProcess()
    agent = AsyncAgent(
        model="m", provider={"id": "p"}, session_id="s1", persist_session=True, process=proc
    )

    async def main() -> RunOutput:
        await agent.steer("focus on performance")
        await agent.steer("queue this", follow_up=True)
        return await agent.continue_run()

    out = asyncio.run(main())
    assert [(c, p) for c, p, _ in proc.calls] == [
        ("agent.steer", {"sessionId": "s1", "text": "focus on performance", "followUp": False}),
        ("agent.steer", {"sessionId": "s1", "text": "queue this", "followUp": True}),
        ("agent.continue", {"sessionId": "s1"}),
    ]
    assert out.content == "ok"
