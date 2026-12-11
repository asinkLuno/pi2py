"""Async agent facade over the sidecar.

Mirrors :class:`pi2py.agent.Agent` method-for-method (same constructor
parameters, same :class:`~pi2py.agent.RunOutput` / :class:`~pi2py.agent.RunEvent`
shapes) on an asyncio stack: runs are coroutines, streaming runs are async
generators, and the sidecar process is driven by
:class:`pi2py.async_transport.AsyncPiProcess` instead of a reader thread.

::

    async with AsyncAgent(model=..., provider=...) as agent:
        result = await agent.run("hello")
        async for event in agent.run("hello", stream=True):
            ...
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, overload

from pi2py.agent import (
    McpServer,
    RunEvent,
    RunOutput,
    ThinkingLevel,
    _as_message_list,
    _build_instructions,
    _total_usage,
    load_skill,
    write_audit,
)
from pi2py.async_transport import AsyncPiProcess
from pi2py.render import RunPrinter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Coroutine, Mapping, Sequence

    from rich.console import Console

    from pi2py.transport import Record


class AsyncAgent:
    """Async twin of :class:`pi2py.agent.Agent` — see its docstring for the
    shared semantics (provider shape, sessions, audit, timeouts). Only the
    execution model differs: everything here is a coroutine or async
    generator running on one event loop, so concurrent ``run`` calls
    interleave instead of blocking on a lock."""

    def __init__(
        self,
        *,
        model: str,
        provider: Mapping[str, object],
        instructions: str | Sequence[str] | None = None,
        skills: Sequence[str | Path] | None = None,
        mcp_servers: Sequence[McpServer] | None = None,
        thinking_level: ThinkingLevel | None = None,
        session_id: str | None = None,
        persist_session: bool = False,
        run_timeout: float | None = None,
        name: str | None = None,
        audit_dir: str | Path | None = None,
        process: AsyncPiProcess | None = None,
    ) -> None:
        if thinking_level is not None and thinking_level not in {
            "off",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        }:
            raise ValueError(
                f"invalid thinking_level {thinking_level!r}; "
                f"expected one of {sorted({'off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'})}"
            )
        if persist_session and session_id is None:
            raise ValueError("persist_session=True needs a session_id")
        if run_timeout is not None and run_timeout <= 0:
            raise ValueError("run_timeout must be positive when given")
        self._instructions = _build_instructions(instructions, skills)
        self._payload: dict[str, object] = {
            "model": model,
            "provider": dict(provider),
            "sessionId": session_id,
        }
        if persist_session:
            self._payload["persistSession"] = True
        if run_timeout is not None:
            self._payload["timeoutSeconds"] = run_timeout
        if thinking_level is not None:
            self._payload["thinkingLevel"] = thinking_level
        if mcp_servers:
            self._payload["mcpServers"] = [s.payload() for s in mcp_servers]
        self._run_timeout = run_timeout
        self._process = process
        self._owns_process = process is None
        self._name = name or "run"
        self._audit_dir = Path(audit_dir) if audit_dir is not None else None

    @overload
    def run(
        self, input: str, *, stream: Literal[False] = ...
    ) -> Coroutine[Any, Any, RunOutput]: ...

    @overload
    def run(self, input: str, *, stream: Literal[True]) -> AsyncIterator[RunEvent]: ...

    def run(
        self, input: str, *, stream: bool = False
    ) -> Coroutine[Any, Any, RunOutput] | AsyncIterator[RunEvent]:
        """Run one prompt to completion and return the assistant output.

        With ``stream=True``, return an async generator yielding
        :class:`~pi2py.agent.RunEvent` as pi emits them; the final assistant
        text is the last ``message_end`` event's ``.content``. The sidecar
        run always finishes, even if the generator is abandoned early.
        """
        payload = {**self._payload, "instructions": self._instructions, "input": input}
        if stream:
            return self._run_streaming(payload)
        return self._run(payload)

    @overload
    def run_skill(
        self, skill: str | Path, input: str, *, stream: Literal[False] = ...
    ) -> Coroutine[Any, Any, RunOutput]: ...

    @overload
    def run_skill(
        self, skill: str | Path, input: str, *, stream: Literal[True]
    ) -> AsyncIterator[RunEvent]: ...

    def run_skill(
        self, skill: str | Path, input: str, *, stream: bool = False
    ) -> Coroutine[Any, Any, RunOutput] | AsyncIterator[RunEvent]:
        """``/skill:name input`` equivalent — see :meth:`Agent.run_skill`."""
        body = load_skill(skill)
        base = self._instructions
        payload = {
            **self._payload,
            "instructions": f"{base}\n\n{body}" if base else body,
            "input": input,
        }
        if stream:
            return self._run_streaming(payload)
        return self._run(payload)

    async def clear_session(self) -> bool:
        """Drop this agent's resident session in the sidecar.

        Only meaningful with ``persist_session=True``; returns whether a
        session actually existed. Later runs with the same ``session_id``
        start a fresh transcript.
        """
        if self._process is None:
            return False
        session_id = self._payload.get("sessionId")
        if not isinstance(session_id, str):
            return False
        data = await self._process.request("session.clear", {"sessionId": session_id})
        return bool(data.get("dropped"))

    async def print_response(
        self,
        input: str,
        *,
        markdown: bool = True,
        console: Console | None = None,
    ) -> None:
        """Run a prompt and render it live in the terminal with rich."""
        with RunPrinter(console=console, markdown=markdown) as printer:
            async for event in self.run(input, stream=True):
                printer.handle(event)

    async def _run(self, payload: Mapping[str, object]) -> RunOutput:
        started = time.monotonic()
        try:
            data = await (await self._ensure_process()).request(
                "agent.run", payload, timeout=self._wait_timeout()
            )
        except BaseException as exc:
            write_audit(self._audit_dir, self._name, str(payload.get("input", "")), None, exc)
            raise
        write_audit(self._audit_dir, self._name, str(payload.get("input", "")), data, None)
        messages = _as_message_list(data.get("messages"))
        return RunOutput(
            content=str(data.get("content", "")),
            usage=_total_usage(messages) or None,
            messages=messages,
            new_messages=_as_message_list(data.get("newMessages")),
            elapsed_ms=int((time.monotonic() - started) * 1000),
        )

    def _wait_timeout(self) -> float | None:
        """Transport wait budget: the watchdog fires first, then a short
        grace period for the aborted run's error response to arrive."""
        return (
            None
            if self._run_timeout is None
            else self._run_timeout + 10.0  # _WATCHDOG_GRACE, agent.py
        )

    async def _ensure_process(self) -> AsyncPiProcess:
        """Spawn the sidecar on first use without caching a failed process."""
        if self._process is None:
            proc = AsyncPiProcess()
            await proc.start()
            self._process = proc
        return self._process

    async def _run_streaming(self, payload: Mapping[str, object]) -> AsyncIterator[RunEvent]:
        process = await self._ensure_process()
        events: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        failure: list[BaseException] = []
        input_text = str(payload.get("input", ""))

        def deliver(record: Record) -> None:
            event = record.get("event")
            if record.get("kind") == "agent" and isinstance(event, dict):
                events.put_nowait(RunEvent(type=str(event.get("type", "")), raw=event))

        async def work() -> None:
            try:
                data = await process.request(
                    "agent.run",
                    {**payload, "stream": True},
                    timeout=self._wait_timeout(),
                    on_event=deliver,
                )
            except BaseException as exc:  # noqa: BLE001 — re-raised once the stream drains
                failure.append(exc)
                write_audit(self._audit_dir, self._name, input_text, None, exc)
            else:
                # written before the None sentinel, so the file exists by
                # the time the generator is exhausted
                write_audit(self._audit_dir, self._name, input_text, data, None)
            finally:
                events.put_nowait(None)

        task = asyncio.create_task(work(), name="pi2py-agent-run")
        while True:
            event = await events.get()
            if event is None:
                break
            yield event
        # A generator abandoned early simply stops — work() keeps running
        # to completion (its audit entry still lands), like the sync twin.
        await task
        if failure:
            raise failure[0]

    async def aclose(self) -> None:
        """Close the sidecar process if this Agent spawned it."""
        if self._owns_process and self._process is not None:
            await self._process.close()
            self._process = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()
