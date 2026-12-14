"""Agno-style Agent facade over the sidecar.

``Agent(model=..., instructions=...)`` → ``run(input) -> RunOutput`` with
``.content`` / ``.structured_output`` / ``.usage`` / ``.messages``;
``stream(input) -> RunStream`` yields :class:`RunEvent` and ends in
``.output``; ``session(id)`` keeps one resident conversation for multi-turn
work; ``print_response(input)`` renders the stream with rich.
"""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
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
from pi2py.transport import PiProcess, ProcessHandle, Record, SidecarCommandError

__all__ = (
    "McpServer",
    "RunError",
    "RunEvent",
    "RunOutput",
    "RunStream",
    "Session",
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
    """Token and cost totals over a run, summed per provider turn.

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
                input_tokens=_num(raw.get("input")),
                output_tokens=_num(raw.get("output")),
                cache_read_tokens=_num(raw.get("cacheRead")),
                cache_write_tokens=_num(raw.get("cacheWrite")),
                reasoning_tokens=_num(raw.get("reasoning")),
                total_tokens=_num(raw.get("totalTokens", _computed_total(raw))),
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
class RunOutput:
    """Result of one :class:`Agent` run — agno's RunOutput shape."""

    content: str
    usage: Usage | None = None
    messages: list[dict] = field(default_factory=list)
    """The whole transcript the run ended with."""
    new_messages: list[dict] = field(default_factory=list)
    """Only this run's messages — per-run usage even inside a session."""
    elapsed_ms: int = 0
    """Wall-clock duration of the whole run, in milliseconds."""
    structured_output: Any | None = None
    """Validated instance of the ``output_schema`` passed to ``run``."""
    events: list[RunEvent] = field(default_factory=list)
    """Streamed events, also filled by :meth:`RunStream`."""


@dataclass
class RunEvent:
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


class RunStream(Iterator[RunEvent]):
    """Events of one streaming run; ``.output`` is the result once drained."""

    def __init__(self, events: Iterator[RunEvent], output: Callable[[], RunOutput]) -> None:
        self._events = events
        self._output = output
        self.collected: list[RunEvent] = []
        self._done = False

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> RunEvent:
        try:
            event = next(self._events)
        except StopIteration:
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

    def drain(self) -> RunOutput:
        """Consume the remaining events and return ``.output``."""
        for _ in self:
            pass
        return self.output


class RunError(SidecarCommandError):
    """A run the sidecar refused or the provider failed.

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


class _AgentCore:
    """State shared by :class:`Agent` and :class:`AsyncAgent`.

    One place for constructor validation, the ``agent.run`` payload and the
    structured-output retry loop, so the sync and async facades cannot drift
    apart. Subclasses own the transport-specific process handle and the
    request methods.
    """

    _instructions: str | None
    _payload: dict[str, Any]
    _run_timeout: float | None
    _structured_retries: int
    _name: str
    _audit_dir: Path | None
    _owns_process: bool

    def _init_core(
        self,
        *,
        model: str,
        provider: Provider | Mapping[str, object] | None,
        registry: ModelRegistry | None,
        instructions: str | Sequence[str] | None,
        skills: Sequence[str | Path] | None,
        include_default_skills: bool,
        mcp_servers: Sequence[McpServer] | None,
        thinking_level: ThinkingLevel | None,
        run_timeout: float | None,
        structured_retries: int,
        name: str | None,
        audit_dir: str | Path | None,
        owns_process: bool,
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
        self._owns_process = owns_process
        self._name = name or "run"
        self._audit_dir = Path(audit_dir) if audit_dir is not None else None

    def _wait_timeout(self) -> float | None:
        """Transport wait budget: the watchdog fires first, then a short
        grace period for the aborted run's error response to arrive."""
        return None if self._run_timeout is None else self._run_timeout + _WATCHDOG_GRACE

    def _base_payload(
        self, instructions: str | None, input: str, extra: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {**self._payload, "instructions": instructions, "input": input, **extra}

    def _structured_plan(
        self, instructions: str | None, input: str, schema: type[BaseModel]
    ) -> Generator[tuple[str | None, str], RunOutput, RunOutput]:
        """Coroutine of requests for one structured run.

        Yields ``(instructions, prompt)`` to send and receives the resulting
        :class:`RunOutput` via ``send``; a reply that fails validation feeds
        the error back into the next prompt, up to ``_structured_retries``
        times. The return value is the merged output.
        """
        ask = (
            f"{instructions}\n\n{schema_prompt(schema)}" if instructions else schema_prompt(schema)
        )
        prompt = input
        attempts: list[RunOutput] = []
        for attempt in range(self._structured_retries + 1):
            out = yield (ask, prompt)
            attempts.append(out)
            try:
                parsed = parse_structured(out.content, schema)
            except StructuredOutputError as exc:
                if attempt == self._structured_retries:
                    raise
                prompt = (
                    f"{input}\n\nYour previous reply was not valid JSON for the schema: {exc}. "
                    "Reply again with the JSON document only."
                )
                continue
            return _merged(attempts, content=out.content, structured_output=parsed)
        raise AssertionError("unreachable")

    def _with_skill(self, body: str) -> str | None:
        """Base instructions with a skill body forced after them."""
        base = self._instructions
        return f"{base}\n\n{body}" if base else body


def _drive(
    plan: Generator[tuple[str | None, str], RunOutput, RunOutput],
    call: Callable[[str | None, str], RunOutput],
) -> RunOutput:
    """Run a :meth:`_AgentCore._structured_plan` to completion, synchronously."""
    pair = next(plan)
    while True:
        try:
            pair = plan.send(call(*pair))
        except StopIteration as stop:
            return stop.value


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


def _merged(attempts: list[RunOutput], *, content: str, structured_output: Any) -> RunOutput:
    """One output over several attempts: usage and events add up, content is the last."""
    usage = None
    for a in attempts:
        usage = a.usage if usage is None else usage + (a.usage or Usage())
    messages: list[dict] = []
    events: list[RunEvent] = []
    for a in attempts:
        messages += a.new_messages
        events += a.events
    return RunOutput(
        content=content,
        usage=usage,
        messages=messages,
        new_messages=messages,
        elapsed_ms=sum(a.elapsed_ms for a in attempts),
        structured_output=structured_output,
        events=events,
    )


def _run_output(data: Record, started: float, events: list[RunEvent] | None = None) -> RunOutput:
    """Build a :class:`RunOutput` from an ``agent.run`` response record."""
    messages = _as_message_list(data.get("messages"))
    new_messages = _as_message_list(data.get("newMessages"))
    return RunOutput(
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
    usage = Usage.from_messages(_as_message_list(data.get("messages")))
    return usage.as_dict() if usage is not None else None


class Session:
    """One resident conversation inside the sidecar.

    Created by :meth:`Agent.session`. While it exists, runs carry its id and
    ``persistSession`` so the in-memory transcript continues turn to turn
    without history being re-sent; :meth:`steer` and :meth:`continue_` act
    on it. Leaving the ``with`` block (or :meth:`clear`) drops it.
    """

    def __init__(self, agent: Agent, session_id: str) -> None:
        self.agent = agent
        self.session_id = session_id

    def run(self, input: str, *, output_schema: type[BaseModel] | None = None) -> RunOutput:
        """One turn on the resident transcript."""
        return self.agent._run(
            self.agent._instructions, input, self._extra(), output_schema=output_schema
        )

    def stream(self, input: str) -> RunStream:
        return self.agent._stream(self.agent._instructions, input, self._extra())

    def steer(self, text: str, *, follow_up: bool = False) -> None:
        """Inject guidance into a run in flight (queued on the sidecar agent and fed to the model on the run's next request; ``follow_up=True`` waits for the current run to finish)."""
        self.agent._steer(self.session_id, text, follow_up=follow_up)

    def continue_(self) -> RunOutput:
        """Start the next turn without new input (pi's ``Agent.continue()``; queued steer/follow-up messages become that turn's user messages)."""
        return self.agent._continue(self.session_id)

    def clear(self) -> bool:
        """Drop the resident agent; returns whether one existed."""
        return self.agent._clear(self.session_id)

    def _extra(self) -> dict[str, Any]:
        return {"sessionId": self.session_id, "persistSession": True}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.clear()


class Agent(_AgentCore):
    """A pi agent bound to one provider + model.

    ``model`` names a model; ``provider`` (a :class:`pi2py.model.Provider` or
    a models.json entry) is the provider offering it. Without ``provider``,
    ``model`` is resolved through ``registry`` — ``"provider/model"`` or a
    bare id unique across providers — defaulting to pi's
    ``~/.pi/agent/models.json``.

    ``run_timeout`` (seconds, > 0) arms a sidecar watchdog that aborts a hung
    run — a wedged stream cannot block the caller forever.

    ``audit_dir`` (with ``name``) turns on per-run audit logging: every
    ``run``/``run_skill`` writes one summary JSONL entry — input, output,
    aggregated usage, or the error — to
    ``<audit_dir>/<name>-<timestamp>-<id>.jsonl``.

    ``skills`` turns on pi's native skill mechanism: each path is scanned
    (``SKILL.md`` roots and loose ``.md`` children — see :mod:`pi2py.skills`),
    every skill's name/description/location is listed in the system prompt,
    and the model loads a matching skill's body on demand through the
    sidecar's ``read_skill`` tool. ``include_default_skills=True`` adds the
    standard pi locations. :meth:`run_skill` stays the explicit
    force-injection path for one run.

    ``structured_retries`` is how often a failed structured output
    (``output_schema``) is asked again with the validation error.

    Each Agent owns one sidecar process unless ``process`` passes an
    existing :class:`PiProcess` to share.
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

    # -- runs ----------------------------------------------------------------

    def run(
        self, input: str, *, output_schema: type[BaseModel] | None = None, stream: bool = False
    ) -> RunOutput | RunStream:
        """Run one prompt to completion and return the assistant output.

        ``output_schema`` makes the reply a validated instance of that
        pydantic model, on ``.structured_output``. ``stream=True`` is
        deprecated: use :meth:`stream`.
        """
        if stream:
            warnings.warn(
                "Agent.run(stream=True) is deprecated; use Agent.stream(input)",
                DeprecationWarning,
                stacklevel=2,
            )
            return self.stream(input)
        return self._run(self._instructions, input, {}, output_schema=output_schema)

    def stream(self, input: str) -> RunStream:
        """Run one prompt, yielding :class:`RunEvent` as pi emits them.

        The sidecar run always finishes, even if the stream is abandoned
        early. ``.output`` is the result once drained.
        """
        return self._stream(self._instructions, input, {})

    def run_skill(
        self, skill: str | Path, input: str, *, output_schema: type[BaseModel] | None = None
    ) -> RunOutput:
        """``/skill:name input`` equivalent: run one prompt with a skill's
        full instructions force-injected, for this run only.

        ``skill`` is a path to a SKILL.md file or its directory — no name
        discovery; the caller owns where skills live. The skill body is
        appended after this agent's base instructions; later ``run`` calls
        are unaffected.
        """
        return self._run(
            self._with_skill(load_skill(skill)), input, {}, output_schema=output_schema
        )

    def session(self, session_id: str) -> Session:
        """A resident conversation with this agent's model and instructions."""
        return Session(self, session_id)

    def print_response(
        self,
        input: str,
        *,
        markdown: bool = True,
        console: Console | None = None,
    ) -> None:
        """Run a prompt and render it live in the terminal with rich."""
        with RunPrinter(console=console, markdown=markdown) as printer:
            for event in self.stream(input):
                printer.handle(event)

    # -- internals -----------------------------------------------------------

    def _run(
        self,
        instructions: str | None,
        input: str,
        extra: Mapping[str, Any],
        *,
        output_schema: type[BaseModel] | None,
    ) -> RunOutput:
        if output_schema is not None:
            return _drive(
                self._structured_plan(instructions, input, output_schema),
                lambda ask, prompt: self._run(ask, prompt, extra, output_schema=None),
            )
        payload = self._base_payload(instructions, input, extra)
        started = time.monotonic()
        try:
            data = self._ensure_process().request(
                "agent.run", payload, timeout=self._wait_timeout()
            )
        except SidecarCommandError as exc:
            error: BaseException = RunError(str(exc))
            self._write_audit(input, None, error)
            raise error from exc
        except BaseException as exc:
            self._write_audit(input, None, exc)
            raise
        self._write_audit(input, data, None)
        return _run_output(data, started)

    def _stream(self, instructions: str | None, input: str, extra: Mapping[str, Any]) -> RunStream:
        payload = self._base_payload(instructions, input, extra)
        process = self._ensure_process()
        events: queue.SimpleQueue[RunEvent | None] = queue.SimpleQueue()
        result: list[Record] = []
        t0: list[float] = []
        failure: list[BaseException] = []

        def deliver(record: Record) -> None:
            event = record.get("event")
            if record.get("kind") == "agent" and isinstance(event, dict):
                events.put(RunEvent(type=str(event.get("type", "")), raw=event))

        def work() -> None:
            t0.append(time.monotonic())
            try:
                data = process.request(
                    "agent.run",
                    {**payload, "stream": True},
                    on_event=deliver,
                    timeout=self._wait_timeout(),
                )
            except SidecarCommandError as exc:
                failure.append(RunError(str(exc)))
                self._write_audit(input, None, exc)
            except BaseException as exc:  # noqa: BLE001 — re-raised by the generator once the stream drains
                failure.append(exc)
                self._write_audit(input, None, exc)
            else:
                # written before the None sentinel, so the file exists by
                # the time the generator is exhausted
                self._write_audit(input, data, None)
                result.append(data)
            finally:
                events.put(None)

        def generate() -> Iterator[RunEvent]:
            threading.Thread(target=work, name="pi2py-agent-run", daemon=True).start()
            while True:
                event = events.get()
                if event is None:
                    if failure:
                        raise failure[0]
                    return
                yield event

        collected: list[RunEvent] = []

        def consume() -> Iterator[RunEvent]:
            for event in generate():
                collected.append(event)
                yield event

        return RunStream(consume(), lambda: _run_output(result[0], t0[0], collected))

    def _steer(self, session_id: str, text: str, *, follow_up: bool) -> None:
        self._ensure_process().request(
            "agent.steer",
            {"sessionId": session_id, "text": text, "followUp": follow_up},
        )

    def _continue(self, session_id: str) -> RunOutput:
        started = time.monotonic()
        try:
            data = self._ensure_process().request(
                "agent.continue", {"sessionId": session_id}, timeout=self._wait_timeout()
            )
        except BaseException as exc:
            self._write_audit("(continue)", None, exc)
            raise
        self._write_audit("(continue)", data, None)
        return _run_output(data, started)

    def _clear(self, session_id: str) -> bool:
        if self._process is None:
            return False
        data = self._process.request("session.clear", {"sessionId": session_id})
        return bool(data.get("dropped"))

    def _ensure_process(self) -> ProcessHandle:
        """Spawn the sidecar on first use without caching a failed process."""
        if self._process is None:
            proc = PiProcess()
            proc.start()
            self._process = proc
        return self._process

    def _write_audit(self, input: str, data: Record | None, error: BaseException | None) -> None:
        write_audit(self._audit_dir, self._name, input, data, error)

    def close(self) -> None:
        """Close the sidecar process if this Agent spawned it."""
        if self._owns_process and self._process is not None:
            self._process.close()
            self._process = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def write_audit(
    audit_dir: Path | None,
    name: str,
    input: str,
    data: Record | None,
    error: BaseException | None,
) -> None:
    """One summary entry per run to ``<audit_dir>/<name>-<ts>-<id>.jsonl``.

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
