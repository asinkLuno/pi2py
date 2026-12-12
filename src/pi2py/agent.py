"""Agno-style Agent facade over the sidecar.

Mirrors the slice of agno's Agent API that pi can honor today:
``Agent(model=..., provider=..., instructions=..., session_id=...)``,
``run(input) -> RunOutput`` with ``.content`` / ``.usage`` / ``.messages``,
streaming ``run(input, stream=True) -> Iterator[RunEvent]``, and
``print_response(input)`` rendering the stream with rich.
"""

import json
import queue
import re
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self, overload

from rich.console import Console

from pi2py.config import THINKING_LEVELS, ThinkingLevel
from pi2py.render import RunPrinter
from pi2py.skills import Skill, default_skill_dirs, load_skill, load_skills
from pi2py.transport import PiProcess, ProcessHandle, Record

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

# Extra seconds the transport waits past the sidecar watchdog before giving
# up on its own, so an aborted run's error response can arrive first.
_WATCHDOG_GRACE = 10.0


def _build_instructions(instructions: str | Sequence[str] | None) -> str | None:
    if isinstance(instructions, str):
        return instructions
    return "\n".join(instructions) if instructions is not None else None


def _sanitize_audit_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("._")
    return cleaned or "run"


def _total_usage(messages: list[dict]) -> dict[str, int | float]:
    """Sum numeric usage counters over all messages.

    Each assistant message's ``usage`` covers only its own provider turn;
    a tool-using run spans several, so totals must be summed. Non-numeric
    values (booleans, nested dicts like ``cost``) are skipped.
    """
    totals: dict[str, int | float] = {}
    for m in messages:
        for k, v in (m.get("usage") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                totals[k] = totals.get(k, 0) + v
    return totals


def _as_message_list(value: object) -> list[dict]:
    """Coerce a sidecar ``messages``/``newMessages`` field to a list of dicts."""
    return [m for m in value if isinstance(m, dict)] if isinstance(value, list) else []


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
            return {
                "url": self.url,
                **self.options(),
            }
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


@dataclass
class RunOutput:
    """Result of one :meth:`Agent.run` — agno's RunOutput shape."""

    content: str
    usage: dict | None = None
    messages: list[dict] = field(default_factory=list)
    new_messages: list[dict] = field(default_factory=list)
    """Only this run's messages — per-run usage even on a persistent session."""
    elapsed_ms: int = 0
    """Wall-clock duration of the whole run, in milliseconds."""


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


def _run_output(data: Record, started: float) -> RunOutput:
    """Build a :class:`RunOutput` from an ``agent.run`` response record."""
    messages = _as_message_list(data.get("messages"))
    return RunOutput(
        content=str(data.get("content", "")),
        usage=_total_usage(messages) or None,
        messages=messages,
        new_messages=_as_message_list(data.get("newMessages")),
        elapsed_ms=int((time.monotonic() - started) * 1000),
    )


class _AgentCore:
    """State shared by :class:`Agent` and :class:`AsyncAgent`.

    One place for constructor validation and the ``agent.run`` payload built
    from it, so the sync and async facades cannot drift apart. Subclasses own
    the transport-specific process handle and the run methods.
    """

    _instructions: str | None
    _payload: dict[str, Any]
    _run_timeout: float | None
    _name: str
    _audit_dir: Path | None
    _owns_process: bool

    def _init_core(
        self,
        *,
        model: str,
        provider: Mapping[str, object],
        instructions: str | Sequence[str] | None,
        skills: Sequence[str | Path] | None,
        include_default_skills: bool = False,
        mcp_servers: Sequence[McpServer] | None,
        thinking_level: ThinkingLevel | None,
        session_id: str | None,
        persist_session: bool,
        run_timeout: float | None,
        name: str | None,
        audit_dir: str | Path | None,
        owns_process: bool,
    ) -> None:
        if thinking_level is not None and thinking_level not in THINKING_LEVELS:
            raise ValueError(
                f"invalid thinking_level {thinking_level!r}; "
                f"expected one of {sorted(THINKING_LEVELS)}"
            )
        if persist_session and session_id is None:
            raise ValueError("persist_session=True needs a session_id")
        if run_timeout is not None and run_timeout <= 0:
            raise ValueError("run_timeout must be positive when given")
        skill_paths: list[str | Path] = list(skills) if skills else []
        if include_default_skills:
            skill_paths.extend(default_skill_dirs())
        self._skills: list[Skill] = load_skills(skill_paths) if skill_paths else []
        self._instructions = _build_instructions(instructions)
        self._payload = {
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
        if self._skills:
            self._payload["skills"] = [s.payload() for s in self._skills]
        self._owns_process = owns_process
        self._name = name or "run"
        self._audit_dir = Path(audit_dir) if audit_dir is not None else None

    def _wait_timeout(self) -> float | None:
        """Transport wait budget: the watchdog fires first, then a short
        grace period for the aborted run's error response to arrive."""
        return None if self._run_timeout is None else self._run_timeout + _WATCHDOG_GRACE

    def _require_resident(self, what: str) -> str:
        session_id = self._payload.get("sessionId")
        if not isinstance(session_id, str) or not self._payload.get("persistSession"):
            raise ValueError(f"{what} requires session_id and persist_session=True")
        return session_id

    def _with_skill(self, body: str) -> str:
        """Base instructions with a skill body forced after them."""
        base = self._instructions
        return f"{base}\n\n{body}" if base else body


class Agent(_AgentCore):
    """A pi agent bound to one provider + model.

    ``provider`` is a models.json custom-provider entry (dict with ``id``,
    ``baseUrl``, ``api``, ``apiKey``, ``compat``, ``models``) — the same shape
    pi's models.json uses. ``api`` picks the stream implementation
    (``openai-completions``, ``anthropic-messages`` or ``openai-responses``);
    ``sessionHeader`` names a request header that must carry the session id
    (``opencode-go`` needs ``x-opencode-session``). Each Agent owns one sidecar process unless
    ``process`` passes an existing :class:`PiProcess` to share.

    With ``persist_session=True`` and a ``session_id``, the in-sidecar agent
    stays resident between runs: each run continues the same in-memory
    transcript, and history is not re-sent. :meth:`clear_session` drops it.
    Without it, each run starts fresh (``session_id`` is still forwarded to
    the provider for prompt caching) and no multi-turn history survives.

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
    standard pi locations (``~/.pi/agent/skills``, ``~/.agents/skills`` and
    their project-level twins in the cwd). :meth:`run_skill` stays the
    explicit force-injection path for one run.
    """

    def __init__(
        self,
        *,
        model: str,
        provider: Mapping[str, object],
        instructions: str | Sequence[str] | None = None,
        skills: Sequence[str | Path] | None = None,
        include_default_skills: bool = False,
        mcp_servers: Sequence[McpServer] | None = None,
        thinking_level: ThinkingLevel | None = None,
        session_id: str | None = None,
        persist_session: bool = False,
        run_timeout: float | None = None,
        name: str | None = None,
        audit_dir: str | Path | None = None,
        process: ProcessHandle | None = None,
    ) -> None:
        self._process = process
        self._init_core(
            model=model,
            provider=provider,
            instructions=instructions,
            skills=skills,
            include_default_skills=include_default_skills,
            mcp_servers=mcp_servers,
            thinking_level=thinking_level,
            session_id=session_id,
            persist_session=persist_session,
            run_timeout=run_timeout,
            name=name,
            audit_dir=audit_dir,
            owns_process=process is None,
        )

    @overload
    def run(self, input: str, *, stream: Literal[False] = ...) -> RunOutput: ...

    @overload
    def run(self, input: str, *, stream: Literal[True]) -> Iterator[RunEvent]: ...

    def run(self, input: str, *, stream: bool = False) -> "RunOutput | Iterator[RunEvent]":
        """Run one prompt to completion and return the assistant output.

        With ``stream=True``, return a generator yielding :class:`RunEvent`
        as pi emits them; the final assistant text is the last ``message_end``
        event's ``.content``. The sidecar run always finishes, even if the
        generator is abandoned early.
        """
        return self._run(self._instructions, input, stream)

    @overload
    def run_skill(
        self, skill: str | Path, input: str, *, stream: Literal[False] = ...
    ) -> RunOutput: ...

    @overload
    def run_skill(
        self, skill: str | Path, input: str, *, stream: Literal[True]
    ) -> Iterator[RunEvent]: ...

    def run_skill(
        self, skill: str | Path, input: str, *, stream: bool = False
    ) -> "RunOutput | Iterator[RunEvent]":
        """``/skill:name input`` equivalent: run one prompt with a skill's
        full instructions force-injected, for this run only.

        ``skill`` is a path to a SKILL.md file or its directory — no name
        discovery; the caller owns where skills live. The skill body is
        appended after this agent's base instructions; later ``run`` calls
        are unaffected.
        """
        body = load_skill(skill)
        return self._run(self._with_skill(body), input, stream)

    def steer(self, text: str, *, follow_up: bool = False) -> None:
        """Inject guidance into a resident session's run in flight.

        Calls :meth:`run` from one thread and ``steer`` from another while it
        is still going: the text is queued as a user message on the sidecar's
        agent and is fed into the model on the run's next request — no new
        run starts, the transcript keeps flowing. ``follow_up=True`` queues
        the text to be delivered only after the current run completes.
        Requires ``session_id`` and ``persist_session=True`` — detached runs
        have no resident agent to steer. If no run is in flight the message
        simply waits in the queue and is delivered at the next run's start.
        """
        session_id = self._require_resident("steer")
        self._ensure_process().request(
            "agent.steer",
            {"sessionId": session_id, "text": text, "followUp": follow_up},
        )

    def continue_run(self) -> RunOutput:
        """Continue the resident session's transcript.

        Forwards pi's ``Agent.continue()`` — start the next turn without new
        input. Queued steering/follow-up messages (see :meth:`steer`) are
        delivered as that turn's user messages; if the transcript ends in an
        unanswered user or tool-result message (a run aborted before the
        model replied), generation restarts from it. Ends in an error when
        the transcript already holds a completed assistant message and no
        queue holds anything. Requires ``session_id`` and
        ``persist_session=True``; audited like any run.
        """
        session_id = self._require_resident("continue_run")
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

    def clear_session(self) -> bool:
        """Drop this agent's resident session in the sidecar.

        Only meaningful with ``persist_session=True`` — without it nothing is
        resident. Returns whether a session actually existed. Later runs
        with the same ``session_id`` start a fresh transcript.
        """
        if self._process is None:
            return False
        session_id = self._payload.get("sessionId")
        if not isinstance(session_id, str):
            return False
        data = self._process.request("session.clear", {"sessionId": session_id})
        return bool(data.get("dropped"))

    def _run(
        self, instructions: str | None, input: str, stream: bool
    ) -> "RunOutput | Iterator[RunEvent]":
        payload = {**self._payload, "instructions": instructions, "input": input}
        if stream:
            return self._run_streaming(payload)
        started = time.monotonic()
        try:
            data = self._ensure_process().request(
                "agent.run", payload, timeout=self._wait_timeout()
            )
        except BaseException as exc:
            self._write_audit(input, None, exc)
            raise
        self._write_audit(input, data, None)
        return _run_output(data, started)

    def print_response(
        self,
        input: str,
        *,
        markdown: bool = True,
        console: Console | None = None,
    ) -> None:
        """Run a prompt and render it live in the terminal with rich."""
        with RunPrinter(console=console, markdown=markdown) as printer:
            for event in self.run(input, stream=True):
                printer.handle(event)

    def _ensure_process(self) -> ProcessHandle:
        """Spawn the sidecar on first use without caching a failed process."""
        if self._process is None:
            proc = PiProcess()
            proc.start()
            self._process = proc
        return self._process

    def _run_streaming(self, payload: Mapping[str, object]) -> Iterator[RunEvent]:
        process = self._ensure_process()
        events: queue.SimpleQueue[RunEvent | None] = queue.SimpleQueue()
        failure: list[BaseException] = []

        def deliver(record: Record) -> None:
            event = record.get("event")
            if record.get("kind") == "agent" and isinstance(event, dict):
                events.put(RunEvent(type=str(event.get("type", "")), raw=event))

        def work() -> None:
            try:
                data = process.request(
                    "agent.run",
                    {**payload, "stream": True},
                    on_event=deliver,
                )
            except BaseException as exc:  # noqa: BLE001 — re-raised by the generator once the stream drains
                failure.append(exc)
                self._write_audit(str(payload.get("input", "")), None, exc)
            else:
                # written before the None sentinel, so the file exists by
                # the time the generator is exhausted
                self._write_audit(str(payload.get("input", "")), data, None)
            finally:
                events.put(None)

        threading.Thread(target=work, name="pi2py-agent-run", daemon=True).start()
        while True:
            event = events.get()
            if event is None:
                if failure:
                    raise failure[0]
                return
            yield event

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
    entry: dict[str, object] = {
        "ts": time.time(),
        "name": name,
        "input": input,
    }
    if error is not None:
        entry["error"] = repr(error)
    else:
        assert data is not None
        messages = data.get("messages")
        entry["content"] = str(data.get("content", ""))
        entry["usage"] = _total_usage(messages if isinstance(messages, list) else [])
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
