"""Async agent facade over the sidecar.

:class:`AsyncAgent` is the async twin of :class:`pi2py.agent.Agent` — see its
docstring for the shared semantics (model resolution, structured output,
steering, audit, timeouts). Only the execution model differs: ``prompt`` is a
coroutine and ``stream`` an async generator on one event loop, so concurrent
agents interleave instead of blocking on a thread.

Every agent without an explicit ``process`` shares one sidecar per event loop.
"""

import asyncio
import time
from typing import TYPE_CHECKING, Any, Self

from pi2py.agent import (
    _DEFAULT_STRUCTURED_RETRIES,
    _AgentCore,
    _as_message_list,
    _reply,
    write_audit,
)
from pi2py.async_transport import AsyncProcessHandle, Record, shared_async_process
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

from pi2py.agent import AgentError, AgentEvent, McpServer, Reply, Usage

__all__ = (
    "AgentError",
    "AgentEvent",
    "AsyncAgent",
    "AsyncEventStream",
    "McpServer",
    "Reply",
    "Usage",
)


class AsyncEventStream:
    """Events of one streaming async turn; ``.output`` is the :class:`Reply` once drained."""

    def __init__(
        self, events: AsyncIterator[AgentEvent], output: Callable[[AsyncEventStream], Reply]
    ) -> None:
        self._events = events
        self._output = output
        self.collected: list[AgentEvent] = []
        self._done = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> AgentEvent:
        try:
            event = await anext(self._events)
        except StopAsyncIteration:
            self._done = True
            raise
        self.collected.append(event)
        return event

    @property
    def output(self) -> Reply:
        """The finished turn's reply; only valid after the stream is exhausted."""
        if not self._done:
            raise RuntimeError("stream is not exhausted yet — iterate it to the end first")
        return self._output(self)

    async def drain(self) -> Reply:
        """Consume the remaining events and return ``.output``."""
        async for _ in self:
            pass
        return self.output

    async def print(self, *, markdown: bool = True, console: Console | None = None) -> Reply:
        """Render the stream live in the terminal with rich and return ``.output``."""
        with RunPrinter(console=console, markdown=markdown) as printer:
            async for event in self:
                printer.handle(event)
        return self.output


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
        structured_retries: int = _DEFAULT_STRUCTURED_RETRIES,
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
        )

    async def prompt(
        self,
        input: str,
        *,
        output_schema: type[BaseModel] | None = None,
        skill: str | Path | None = None,
    ) -> Reply:
        """Run one turn to completion; see :meth:`pi2py.agent.Agent.prompt`."""
        instructions = (
            self._with_skill(load_skill(skill)) if skill is not None else self._instructions
        )
        if output_schema is not None:

            async def call(ask: str | None, prompt: str) -> Reply:
                return await self._turn(ask, prompt)

            return await _adrive(self._structured_plan(instructions, input, output_schema), call)
        return await self._turn(instructions, input)

    def stream(self, input: str) -> AsyncEventStream:
        """Run one turn, yielding :class:`AgentEvent`; ``.output`` is the reply once drained."""
        return self._stream(self._instructions, input)

    async def steer(self, text: str, *, follow_up: bool = False) -> None:
        """Inject guidance into a turn in flight; see :meth:`pi2py.agent.Agent.steer`."""
        await (await self._ensure_process()).request(
            "agent.steer", {"sessionId": self._id, "text": text, "followUp": follow_up}
        )

    async def continue_run(self) -> Reply:
        """Start the next turn without new input; see :meth:`pi2py.agent.Agent.continue_run`."""
        return await self._ask("agent.continue", {"sessionId": self._id}, "(continue)")

    async def reset(self) -> None:
        """Forget the conversation here and in the sidecar."""
        await (await self._ensure_process()).request("session.clear", {"sessionId": self._id})
        self.messages = []

    # -- internals -----------------------------------------------------------

    async def _turn(self, instructions: str | None, input: str) -> Reply:
        return await self._ask("agent.run", self._base_payload(instructions, input), input)

    async def _ask(self, command: str, payload: dict[str, Any], input: str) -> Reply:
        started = time.monotonic()
        try:
            data = await (await self._ensure_process()).request(
                command, payload, timeout=self._wait_timeout()
            )
        except SidecarCommandError as exc:
            error: BaseException = AgentError(str(exc))
            write_audit(self._audit_dir, self._name, input, None, error)
            raise error from exc
        except BaseException as exc:
            write_audit(self._audit_dir, self._name, input, None, exc)
            raise
        write_audit(self._audit_dir, self._name, input, data, None)
        reply = _reply(data, started)
        self.messages = reply.messages
        return reply

    def _stream(self, instructions: str | None, input: str) -> AsyncEventStream:
        payload = self._base_payload(instructions, input)
        events: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        result: list[Record] = []
        t0: list[float] = []
        failure: list[BaseException] = []

        def deliver(record: Record) -> None:
            event = record.get("event")
            if record.get("kind") == "agent" and isinstance(event, dict):
                events.put_nowait(AgentEvent(type=str(event.get("type", "")), raw=event))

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
                failure.append(AgentError(str(exc)))
                write_audit(self._audit_dir, self._name, input, None, exc)
            except BaseException as exc:  # noqa: BLE001 — re-raised once the stream drains
                failure.append(exc)
                write_audit(self._audit_dir, self._name, input, None, exc)
            else:
                # written before the None sentinel, so the file exists by
                # the time the generator is exhausted
                write_audit(self._audit_dir, self._name, input, data, None)
                result.append(data)
                self.messages = _as_message_list(data.get("messages"))
            finally:
                events.put_nowait(None)

        async def generate() -> AsyncIterator[AgentEvent]:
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

        return AsyncEventStream(
            generate(), lambda stream: _reply(result[0], t0[0], stream.collected)
        )

    async def _ensure_process(self) -> AsyncProcessHandle:
        return self._process if self._process is not None else await shared_async_process()


async def _adrive(
    plan: Generator[tuple[str | None, str], Reply, Reply],
    call: Callable[[str | None, str], Awaitable[Reply]],
) -> Reply:
    """Async form of :func:`pi2py.agent._drive`."""
    pair = next(plan)
    while True:
        try:
            pair = plan.send(await call(*pair))
        except StopIteration as stop:
            return stop.value
