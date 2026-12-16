"""A conversation with a pi agent.

``Agent(model=..., instructions=...)`` is one conversation, driven by asyncio:

* ``await prompt(input) -> Reply`` — one turn, ``.content`` / ``.structured_output``
  / ``.usage``;
* ``stream(input) -> EventStream`` — the same turn as :class:`AgentEvent`\\ s
  as pi emits them (``async for event in stream``, or ``await stream.print()``
  to render them live);
* ``await steer(text)`` / ``await continue_run()`` — reach into a turn in flight
  or start the next one without new input;
* ``messages`` — the transcript so far, owned here and replayed to the model
  on every turn. ``await reset()`` starts over.

Every agent without an explicit ``process`` shares one sidecar process per
event loop.
"""

import asyncio
import json
import re
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from pydantic import BaseModel
    from rich.console import Console

from pi2py.config import THINKING_LEVELS, ThinkingLevel
from pi2py.model import ModelInfo, ModelRegistry, ModelResolutionError, Provider, ResolvedModel
from pi2py.render import RunPrinter
from pi2py.skills import Skill, default_skill_dirs, load_skill, load_skills
from pi2py.structured import StructuredOutputError, parse_structured, schema_prompt
from pi2py.transport import ProcessHandle, Record, SidecarCommandError, shared_process

__all__ = (
    "Agent",
    "AgentError",
    "AgentEvent",
    "EventStream",
    "McpServer",
    "Reply",
    "Usage",
    "write_audit",
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_STATUS_RE = re.compile(r"\b(?:status|http|error)\D{0,10}([45]\d{2})\b", re.IGNORECASE)

# Extra seconds the transport waits past the sidecar watchdog before giving
# up on its own, so an aborted run's error response can arrive first.
_WATCHDOG_GRACE = 10.0

_DEFAULT_STRUCTURED_RETRIES = 2


def _sanitize_audit_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("._")
    return cleaned or "run"


def _as_message_list(value: object) -> list[dict]:
    """Coerce a sidecar ``messages``/``newMessages`` field to a list of dicts."""
    return [m for m in value if isinstance(m, dict)] if isinstance(value, list) else []


@dataclass(frozen=True)
class Usage:
    """Token and cost totals over a turn, summed per provider turn.

    Field names follow pi's ``usage`` object (``input``, ``output``,
    ``cacheRead``, ``cacheWrite``, ``reasoning``, ``totalTokens``, ``cost``).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0

    @classmethod
    def from_messages(cls, messages: list[dict]) -> Self | None:
        """Sum the ``usage`` of every assistant message; ``None`` if none had one."""
        total = cls()
        seen = False
        for m in messages:
            raw = m.get("usage")
            if not isinstance(raw, Mapping):
                continue
            seen = True
            total += cls(
                input_tokens=int(_num(raw.get("input"))),
                output_tokens=int(_num(raw.get("output"))),
                cache_read_tokens=int(_num(raw.get("cacheRead"))),
                cache_write_tokens=int(_num(raw.get("cacheWrite"))),
                reasoning_tokens=int(_num(raw.get("reasoning"))),
                total_tokens=int(_num(raw.get("totalTokens", _computed_total(raw)))),
                cost=_num(_cost(raw)),
            )
        return total if seen else None

    def __add__(self, other: Self) -> Self:
        return type(self)(
            **{f: getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__}
        )

    def as_dict(self) -> dict[str, int | float]:
        return dict(self.__dict__)


def _num(value: object) -> float:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0.0


def _computed_total(raw: Mapping[str, object]) -> float:
    """pi omits ``totalTokens`` on some providers; it is defined as the token sum."""
    return sum(_num(raw.get(k)) for k in ("input", "output", "cacheRead", "cacheWrite"))


def _cost(raw: Mapping[str, object]) -> object:
    cost = raw.get("cost")
    return cost.get("total", 0) if isinstance(cost, Mapping) else cost


@dataclass
class Reply:
    """The assistant's answer to one :meth:`Agent.prompt`."""

    content: str
    usage: Usage | None = None
    messages: list[dict] = field(default_factory=list)
    """The whole conversation after this turn — the same list as ``agent.messages``."""
    new_messages: list[dict] = field(default_factory=list)
    """Only this turn's messages, including tool calls and their results."""
    elapsed_ms: int = 0
    """Wall-clock duration of the turn, in milliseconds."""
    structured_output: Any | None = None
    """Validated instance of the ``output_schema`` passed to :meth:`Agent.prompt`."""
    events: list[AgentEvent] = field(default_factory=list)
    """Streamed events, filled by :meth:`EventStream`."""


@dataclass
class AgentEvent:
    """One streamed pi AgentEvent (pi-agent-core's vocabulary:
    ``agent_start``/``agent_end``, ``turn_start``/``turn_end``,
    ``message_start``/``message_update``/``message_end``,
    ``tool_execution_*``). ``raw`` is the event as the sidecar sent it.
    """

    type: str
    raw: dict = field(default_factory=dict)

    @property
    def delta(self) -> str:
        """Assistant text delta, when this update is a ``text_delta``."""
        return _ame_delta(self.raw, self.type, "text_delta")

    @property
    def thinking_delta(self) -> str:
        """Reasoning delta, when this update is a ``thinking_delta``."""
        return _ame_delta(self.raw, self.type, "thinking_delta")

    @property
    def message(self) -> dict | None:
        """Full message payload of message_start/end and turn_end events."""
        msg = self.raw.get("message")
        return msg if isinstance(msg, dict) else None

    @property
    def content(self) -> str:
        """Full text of ``message`` (pi-ai's contentText shape)."""
        if self.message is None:
            return ""
        parts = [
            block.get("text")
            for block in self.message.get("content") or []
            if isinstance(block, Mapping) and block.get("type") == "text"
        ]
        return "".join(p for p in parts if isinstance(p, str))


def _ame_delta(raw: Mapping[str, object], event_type: str, kind: str) -> str:
    ame = raw.get("assistantMessageEvent")
    if event_type == "message_update" and isinstance(ame, Mapping) and ame.get("type") == kind:
        delta = ame.get("delta")
        if isinstance(delta, str):
            return delta
    return ""


class EventStream:
    """Events of one streaming turn; ``.output`` is the :class:`Reply` once drained."""

    def __init__(
        self, events: AsyncIterator[AgentEvent], output: Callable[[EventStream], Reply]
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


class AgentError(SidecarCommandError):
    """A turn the sidecar refused or the provider failed.

    ``status_code`` is the provider's HTTP status when the error text
    carries one (401, 429, ...), else ``None``.
    """

    status_code: int | None

    def __init__(self, message: str) -> None:
        super().__init__(message)
        m = _STATUS_RE.search(message)
        self.status_code = int(m.group(1)) if m else None


@dataclass
class McpServer:
    """An MCP server the sidecar connects to, exposing its tools to the agent.

    Exactly one of stdio (``command``/``args``/``env``) or streamable HTTP
    (``url``). ``env``, when given (even ``{}``), *replaces* the default
    inherited environment — PATH and friends are gone unless included.

    ``tool_prefix`` namespaces this server's tools (``db_add`` for a server
    exposing ``add``), so identically-named tools from different servers do
    not shadow each other.

    ``tool_timeout`` is this server's limit on a single tool call, in
    seconds; ``None`` keeps the MCP SDK's own 60 s.
    """

    command: str | None = None
    args: Sequence[str] = ()
    env: Mapping[str, str] | None = None
    url: str | None = None
    tool_prefix: str | None = None
    tool_timeout: float | None = None

    def __post_init__(self) -> None:
        if (self.url is None) == (self.command is None):
            raise ValueError("McpServer needs exactly one of command (stdio) or url (http)")
        if self.tool_prefix is not None and not self.tool_prefix:
            raise ValueError("tool_prefix must be non-empty when given")
        if self.tool_timeout is not None and self.tool_timeout <= 0:
            raise ValueError("tool_timeout must be positive when given")

    def payload(self) -> dict[str, object]:
        if self.url is not None:
            return {"url": self.url, **self.options()}
        return {
            "command": self.command,
            "args": list(self.args),
            **({"env": dict(self.env)} if self.env is not None else {}),
            **self.options(),
        }

    def options(self) -> dict[str, object]:
        """Payload fields both transports share."""
        return {
            **({"toolPrefix": self.tool_prefix} if self.tool_prefix else {}),
            **({"toolTimeoutSeconds": self.tool_timeout} if self.tool_timeout is not None else {}),
        }


class Agent:
    """A pi agent bound to one provider + model, holding one conversation.

    ``model`` names a model; ``provider`` (a :class:`pi2py.model.Provider` or
    a models.json entry) is the provider offering it. Without ``provider``,
    ``model`` is resolved through ``registry`` — ``"provider/model"`` or a
    bare id unique across providers — defaulting to pi's
    ``~/.pi/agent/models.json``.

    ``instructions`` is the system prompt; ``thinking_level`` and ``skills``
    go to pi as they are. Each path in ``skills`` is scanned (``SKILL.md``
    roots and loose ``.md`` children — see :mod:`pi2py.skills`), every
    skill's name/description/location is listed in the system prompt, and the
    model loads a matching skill's body on demand through the sidecar's
    ``read_skill`` tool; ``include_default_skills=True`` adds the standard pi
    locations. :meth:`prompt`\\(\\ ``skill=...``) forces one skill's body
    into a single turn instead.

    ``mcp_servers`` exposes their tools to the agent.

    ``run_timeout`` (seconds, > 0) arms a sidecar watchdog that aborts a hung
    turn — a wedged stream cannot block the caller forever.

    ``structured_retries`` is how often a failed structured output
    (``output_schema``) is asked again with the validation error.

    ``audit_dir`` (with ``name``) turns on per-turn audit logging: every
    :meth:`prompt` writes one summary JSONL entry — input, output, aggregated
    usage, or the error — to ``<audit_dir>/<name>-<timestamp>-<id>.jsonl``.

    Every agent shares the process-wide sidecar unless ``process`` injects
    another :class:`pi2py.transport.PiProcess`.
    """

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
        process: ProcessHandle | None = None,
    ) -> None:
        resolved = _resolve_model(model, provider, registry)
        if thinking_level is not None and thinking_level not in THINKING_LEVELS:
            raise ValueError(
                f"invalid thinking_level {thinking_level!r}; "
                f"expected one of {sorted(THINKING_LEVELS)}"
            )
        if run_timeout is not None and run_timeout <= 0:
            raise ValueError("run_timeout must be positive when given")
        if structured_retries < 0:
            raise ValueError("structured_retries must be >= 0")
        skill_paths: list[str | Path] = list(skills) if skills else []
        if include_default_skills:
            skill_paths.extend(default_skill_dirs())
        self._skills: list[Skill] = load_skills(skill_paths) if skill_paths else []
        self._instructions = (
            instructions if isinstance(instructions, str) else "\n".join(instructions or [])
        ) or None
        self._payload: dict[str, Any] = resolved.payload()
        if run_timeout is not None:
            self._payload["timeoutSeconds"] = run_timeout
        if thinking_level is not None:
            self._payload["thinkingLevel"] = thinking_level
        if mcp_servers:
            self._payload["mcpServers"] = [s.payload() for s in mcp_servers]
        if self._skills:
            self._payload["skills"] = [s.payload() for s in self._skills]
        self._run_timeout = run_timeout
        self._structured_retries = structured_retries
        self._name = name or "run"
        self._audit_dir = Path(audit_dir) if audit_dir is not None else None
        self._id = uuid.uuid4().hex
        self._process = process
        self.messages: list[dict] = []

    # -- turns ----------------------------------------------------------------

    async def prompt(
        self,
        input: str,
        *,
        output_schema: type[BaseModel] | None = None,
        skill: str | Path | None = None,
    ) -> Reply:
        """Run one turn to completion and return the assistant's reply.

        ``output_schema`` makes the reply a validated instance of that
        pydantic model, on ``.structured_output``. ``skill`` is a path to a
        ``SKILL.md`` file or its directory whose body is injected after the
        instructions for this turn only. For events as they arrive, use
        :meth:`stream`.
        """
        instructions = (
            self._with_skill(load_skill(skill)) if skill is not None else self._instructions
        )
        if output_schema is None:
            return await self._turn(instructions, input)
        return await self._structured(instructions, input, output_schema)

    def stream(self, input: str) -> EventStream:
        """Run one turn, yielding :class:`AgentEvent` as pi emits them.

        The turn always finishes, even if the stream is abandoned early.
        ``.output`` is the :class:`Reply` once drained.
        """
        return self._stream(self._instructions, input)

    async def steer(self, text: str, *, follow_up: bool = False) -> None:
        """Inject guidance into a turn in flight.

        The text is queued on the pi agent and fed to the model on its next
        request; ``follow_up=True`` instead waits for the current turn to
        finish. Either way :meth:`continue_run` drains whatever is still
        queued afterwards.
        """
        await (await self._ensure_process()).request(
            "agent.steer", {"sessionId": self._id, "text": text, "followUp": follow_up}
        )

    async def continue_run(self) -> Reply:
        """Start the next turn without new input.

        pi's ``Agent.continue()``: steer/follow-up messages still queued
        become this turn's user messages; after an aborted turn the model
        resumes from its partial reply.
        """
        return await self._ask("agent.continue", {"sessionId": self._id}, "(continue)")

    async def reset(self) -> None:
        """Forget the conversation: the transcript here and the agent the
        sidecar kept for steer/continue."""
        await (await self._ensure_process()).request("session.clear", {"sessionId": self._id})
        self.messages = []

    # -- internals -----------------------------------------------------------

    async def _structured(
        self, instructions: str | None, input: str, schema: type[BaseModel]
    ) -> Reply:
        """One structured turn: up to ``_structured_retries`` retries.

        Each attempt is a real turn, so the model sees its own failed reply;
        the result merges the attempts — usage and events add up, content is
        the last reply's.
        """
        ask = (
            f"{instructions}\n\n{schema_prompt(schema)}" if instructions else schema_prompt(schema)
        )
        prompt = input
        attempts: list[Reply] = []
        for attempt in range(self._structured_retries + 1):
            out = await self._turn(ask, prompt)
            attempts.append(out)
            try:
                parsed = parse_structured(out.content, schema)
            except StructuredOutputError as exc:
                if attempt == self._structured_retries:
                    raise
                prompt = (
                    f"Your previous reply was not valid JSON for the schema: {exc}. "
                    "Reply again with the JSON document only."
                )
                continue
            return _merged(attempts, content=out.content, structured_output=parsed)
        raise AssertionError("unreachable")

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

    def _stream(self, instructions: str | None, input: str) -> EventStream:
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
                # the time the stream is exhausted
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
            # A stream abandoned early simply stops — work() keeps running to
            # completion (its audit entry still lands).
            await task
            if failure:
                raise failure[0]

        return EventStream(generate(), lambda stream: _reply(result[0], t0[0], stream.collected))

    async def _ensure_process(self) -> ProcessHandle:
        return self._process if self._process is not None else await shared_process()

    def _wait_timeout(self) -> float | None:
        """Transport wait budget: the watchdog fires first, then a short
        grace period for the aborted turn's error response to arrive."""
        return None if self._run_timeout is None else self._run_timeout + _WATCHDOG_GRACE

    def _base_payload(self, instructions: str | None, input: str) -> dict[str, Any]:
        """Everything one turn sends: the agent's config, the conversation so
        far and this turn's input. The sidecar replays ``messages`` on a fresh
        pi agent every time, so the transcript lives here, not in the sidecar."""
        return {
            **self._payload,
            "sessionId": self._id,
            "instructions": instructions,
            "messages": self.messages,
            "input": input,
        }

    def _with_skill(self, body: str) -> str | None:
        """Base instructions with a skill body forced after them."""
        base = self._instructions
        return f"{base}\n\n{body}" if base else body


def _resolve_model(
    model: str, provider: Provider | Mapping[str, object] | None, registry: ModelRegistry | None
) -> ResolvedModel:
    """Inline provider wins; otherwise ``model`` is resolved through the registry."""
    if provider is None:
        return (registry or ModelRegistry.default()).resolve(model)
    p = provider if isinstance(provider, Provider) else Provider.model_validate(provider)
    if p.models and not any(m.id == model for m in p.models):
        known = ", ".join(m.id for m in p.models)
        raise ModelResolutionError(f"model {model!r} not in provider {p.id!r}; available: {known}")
    info = next((m for m in p.models if m.id == model), ModelInfo(id=model))
    return ResolvedModel(p, info)


def _merged(attempts: list[Reply], *, content: str, structured_output: Any) -> Reply:
    """One reply over several attempts: usage and events add up, content is the last."""
    usage = None
    for a in attempts:
        usage = a.usage if usage is None else usage + (a.usage or Usage())
    messages: list[dict] = []
    events: list[AgentEvent] = []
    for a in attempts:
        messages += a.new_messages
        events += a.events
    return Reply(
        content=content,
        usage=usage,
        messages=attempts[-1].messages,
        new_messages=messages,
        elapsed_ms=sum(a.elapsed_ms for a in attempts),
        structured_output=structured_output,
        events=events,
    )


def _reply(data: Record, started: float, events: list[AgentEvent] | None = None) -> Reply:
    """Build a :class:`Reply` from an ``agent.run`` response record."""
    messages = _as_message_list(data.get("messages"))
    new_messages = _as_message_list(data.get("newMessages"))
    return Reply(
        content=str(data.get("content", "")),
        usage=Usage.from_messages(new_messages) or Usage.from_messages(messages),
        messages=messages,
        new_messages=new_messages,
        elapsed_ms=int((time.monotonic() - started) * 1000),
        events=events or [],
    )


def _audit_usage(data: Record | None) -> dict[str, int | float] | None:
    if data is None:
        return None
    usage = Usage.from_messages(_as_message_list(data.get("newMessages")))
    return usage.as_dict() if usage is not None else None


def write_audit(
    audit_dir: Path | None,
    name: str,
    input: str,
    data: Record | None,
    error: BaseException | None,
) -> None:
    """One summary entry per turn to ``<audit_dir>/<name>-<ts>-<id>.jsonl``.

    Failures are logged and re-raised by the caller — an audit log that
    only remembers successes is not an audit log. Best effort on the
    write itself: an unwritable audit dir must not lose a finished
    model call, so it complains on stderr instead of raising.
    """
    if audit_dir is None:
        return
    entry: dict[str, object] = {"ts": time.time(), "name": name, "input": input}
    if error is not None:
        entry["error"] = repr(error)
    else:
        assert data is not None
        entry["content"] = str(data.get("content", ""))
        entry["usage"] = _audit_usage(data)
    try:
        audit_dir.mkdir(parents=True, exist_ok=True)
        safe = _sanitize_audit_name(name)
        ts = datetime.now().strftime("%Y%m%dT%H%M%S_%f")
        suffix = uuid.uuid4().hex[:6]
        (audit_dir / f"{safe}-{ts}-{suffix}.jsonl").write_text(
            json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        print(f"pi2py: audit log write failed: {exc!r}", file=sys.stderr)
