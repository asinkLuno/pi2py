"""Async agent facade over the sidecar.

:class:`AsyncAgent` is the async twin of :class:`pi2py.agent.Agent` — see its
docstring for the shared semantics (model resolution, structured output,
audit, timeouts). Only the execution model differs: everything here is a
coroutine or async generator on one event loop, so concurrent ``run`` calls
interleave instead of blocking on a thread.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Self

from pi2py.agent import _AgentCore, _run_output, write_audit
from pi2py.async_transport import AsyncPiProcess, AsyncProcessHandle, Record
from pi2py.render import RunPrinter
from pi2py.skills import load_skill
from pi2py.transport import SidecarCommandError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Mapping, Sequence
    from pathlib import Path

    from pydantic import BaseModel
    from rich.console import Console

    from pi2py.config import ThinkingLevel
    from pi2py.model import ModelRegistry, Provider

from pi2py.agent import McpServer, RunError, RunEvent, RunOutput, Usage

__all__ = (
    "AsyncAgent",
    "AsyncRunStream",
    "AsyncSession",
    "McpServer",
    "RunError",
    "RunEvent",
    "RunOutput",
    "Usage",
)


class AsyncRunStream:
    """Events of one streaming async run; ``.output`` is the result once drained."""

    def __init__(self, events: AsyncIterator[RunEvent], output: Any) -> None:
        self._events = events
        self._output = output
        self.collected: list[RunEvent] = []
        self._done = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> RunEvent:
        try:
            event = await anext(self._events)
        except StopAsyncIteration:
            self._done = True
            raise
        self.collected.append(event)
        return event

    @property
    def output(self) -> RunOutput:
        """The finished run's output; only valid after the stream is exhausted."""
        if not self._done:
            raise RuntimeError("stream is not exhausted yet — iterate it to the end first")
        return self._output()

    async def drain(self) -> RunOutput:
        """Consume the remaining events and return ``.output``."""
        async for _ in self:
            pass
        return self.output


class AsyncSession:
    """Async twin of :class:`pi2py.agent.Session` — one resident conversation."""

    def __init__(self, agent: AsyncAgent, session_id: str) -> None:
        self.agent = agent
        self.session_id = session_id

    async def run(self, input: str, *, output_schema: type[BaseModel] | None = None) -> RunOutput:
        return await self.agent._run(
            self.agent._instructions, input, self._extra(), output_schema=output_schema
        )

    def stream(self, input: str) -> AsyncRunStream:
        return self.agent._stream(self.agent._instructions, input, self._extra())

    async def steer(self, text: str, *, follow_up: bool = False) -> None:
        await self.agent._steer(self.session_id, text, follow_up=follow_up)

    async def continue_(self) -> RunOutput:
        return await self.agent._continue(self.session_id)

    async def clear(self) -> bool:
        return await self.agent._clear(self.session_id)

    def _extra(self) -> dict[str, Any]:
        return {"sessionId": self.session_id, "persistSession": True}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.clear()


class AsyncAgent(_AgentCore):
    def __init__(
        self,
        *,
        model: str,
        provider: Provider | Mapping[str, object] | None = None,
        registry: ModelRegistry | None = None,
        instructions: str | Sequence[str] | None = None,
        skills: Sequence[str | Path] | None = None,
        include_default_skills: bool = False,
        mcp_servers: Sequence[McpServer] | None = None,
        thinking_level: ThinkingLevel | None = None,
        run_timeout: float | None = None,
        structured_retries: int = 2,
        name: str | None = None,
        audit_dir: str | Path | None = None,
        process: AsyncProcessHandle | None = None,
    ) -> None:
        self._process = process
        self._init_core(
            model=model,
            provider=provider,
            registry=registry,
            instructions=instructions,
            skills=skills,
            include_default_skills=include_default_skills,
            mcp_servers=mcp_servers,
            thinking_level=thinking_level,
            run_timeout=run_timeout,
            structured_retries=structured_retries,
            name=name,
            audit_dir=audit_dir,
            owns_process=process is None,
        )

    async def run(self, input: str, *, output_schema: type[BaseModel] | None = None) -> RunOutput:
        """Run one prompt to completion; see :meth:`pi2py.agent.Agent.run`."""
        return await self._run(self._instructions, input, {}, output_schema=output_schema)

    def stream(self, input: str) -> AsyncRunStream:
        """Stream one prompt; ``.output`` is valid once the stream is drained."""
        return self._stream(self._instructions, input, {})

    async def run_skill(
        self, skill: str | Path, input: str, *, output_schema: type[BaseModel] | None = None
    ) -> RunOutput:
        return await self._run(
            self._with_skill(load_skill(skill)), input, {}, output_schema=output_schema
        )

    def session(self, session_id: str) -> AsyncSession:
        return AsyncSession(self, session_id)

    async def print_response(
        self,
        input: str,
        *,
        markdown: bool = True,
        console: Console | None = None,
    ) -> None:
        """Run a prompt and render it live in the terminal with rich."""
        with RunPrinter(console=console, markdown=markdown) as printer:
            async for event in self.stream(input):
                printer.handle(event)

    # -- internals -----------------------------------------------------------

    async def _run(
        self,
        instructions: str | None,
        input: str,
        extra: Mapping[str, Any],
        *,
        output_schema: type[BaseModel] | None,
    ) -> RunOutput:
        if output_schema is not None:

            async def call(ask: str | None, prompt: str) -> RunOutput:
                return await self._run(ask, prompt, extra, output_schema=None)

            return await _adrive(self._structured_plan(instructions, input, output_schema), call)
        payload = self._base_payload(instructions, input, extra)
        started = time.monotonic()
        try:
            data = await (await self._ensure_process()).request(
                "agent.run", payload, timeout=self._wait_timeout()
            )
        except SidecarCommandError as exc:
            error: BaseException = RunError(str(exc))
            write_audit(self._audit_dir, self._name, input, None, error)
            raise error from exc
        except BaseException as exc:
            write_audit(self._audit_dir, self._name, input, None, exc)
            raise
        write_audit(self._audit_dir, self._name, input, data, None)
        return _run_output(data, started)

    def _stream(
        self, instructions: str | None, input: str, extra: Mapping[str, Any]
    ) -> AsyncRunStream:
        payload = self._base_payload(instructions, input, extra)
        events: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        result: list[Record] = []
        t0: list[float] = []
        failure: list[BaseException] = []

        def deliver(record: Record) -> None:
            event = record.get("event")
            if record.get("kind") == "agent" and isinstance(event, dict):
                events.put_nowait(RunEvent(type=str(event.get("type", "")), raw=event))

        async def work() -> None:
            process = await self._ensure_process()
            t0.append(time.monotonic())
            try:
                data = await process.request(
                    "agent.run",
                    {**payload, "stream": True},
                    timeout=self._wait_timeout(),
                    on_event=deliver,
                )
            except SidecarCommandError as exc:
                failure.append(RunError(str(exc)))
                write_audit(self._audit_dir, self._name, input, None, exc)
            except BaseException as exc:  # noqa: BLE001 — re-raised once the stream drains
                failure.append(exc)
                write_audit(self._audit_dir, self._name, input, None, exc)
            else:
                # written before the None sentinel, so the file exists by
                # the time the generator is exhausted
                write_audit(self._audit_dir, self._name, input, data, None)
                result.append(data)
            finally:
                events.put_nowait(None)

        async def generate() -> AsyncIterator[RunEvent]:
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

        async def consume() -> AsyncIterator[RunEvent]:
            async for event in generate():
                yield event

        stream: AsyncRunStream = AsyncRunStream(None, None)  # type: ignore[arg-type]
        stream._events = consume()
        stream._output = lambda: _run_output(result[0], t0[0], stream.collected)
        return stream

    async def _steer(self, session_id: str, text: str, *, follow_up: bool) -> None:
        await (await self._ensure_process()).request(
            "agent.steer", {"sessionId": session_id, "text": text, "followUp": follow_up}
        )

    async def _continue(self, session_id: str) -> RunOutput:
        started = time.monotonic()
        try:
            data = await (await self._ensure_process()).request(
                "agent.continue", {"sessionId": session_id}, timeout=self._wait_timeout()
            )
        except BaseException as exc:
            write_audit(self._audit_dir, self._name, "(continue)", None, exc)
            raise
        write_audit(self._audit_dir, self._name, "(continue)", data, None)
        return _run_output(data, started)

    async def _clear(self, session_id: str) -> bool:
        if self._process is None:
            return False
        data = await self._process.request("session.clear", {"sessionId": session_id})
        return bool(data.get("dropped"))

    async def _ensure_process(self) -> AsyncProcessHandle:
        """Spawn the sidecar on first use without caching a failed process."""
        if self._process is None:
            proc = AsyncPiProcess()
            await proc.start()
            self._process = proc
        return self._process

    async def aclose(self) -> None:
        """Close the sidecar process if this Agent spawned it."""
        if self._owns_process and self._process is not None:
            await self._process.close()
            self._process = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


async def _adrive(
    plan: Generator[tuple[str | None, str], RunOutput, RunOutput],
    call: Callable[[str | None, str], Awaitable[RunOutput]],
) -> RunOutput:
    """Async form of :func:`pi2py.agent._drive`."""
    pair = next(plan)
    while True:
        try:
            pair = plan.send(await call(*pair))
        except StopIteration as stop:
            return stop.value
