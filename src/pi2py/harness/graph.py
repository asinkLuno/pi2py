"""Graph orchestration on pydantic-graph: every node is a function node or an AI node,
and every execution is an attempt.

.. code-block:: python

    class State(BaseModel):
        topic: str = ""

    h = Harness(state_type=State, output_type=Report)

    @h.step
    def collect(ctx) -> str:
        return "raw notes"

    draft = h.ai("draft", "Write about {inputs}")
    score = h.ai("score", "Rate the draft", output=Score)

    h.add(h.start_node → collect, collect → draft, draft → score, score → h.end_node)

    result = await h.run(state=State(topic="graphs"))

Each run is kept in memory with its attempts (``h.runs()``); the
harness stores nothing on disk unless you hand it a :class:`Cache`, which lets a
node whose node id, inputs, state and model were all seen before be skipped.
"""

import asyncio
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from hashlib import sha256
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Protocol, cast

from pydantic import BaseModel
from pydantic_graph import EndMarker, Graph, GraphBuilder, Step, StepContext

from pi2py.agent import Agent, McpServer, Reply, Usage
from pi2py.errors import Pi2pyError
from pi2py.transport import PiProcess, ProcessHandle

from .config import HarnessSettings, NodeSettings
from .messages import MessageLog
from .print import HarnessPrinter

if TYPE_CHECKING:
    from pathlib import Path

    from rich.console import Console

    from pi2py.agent import ThinkingLevel
    from pi2py.model import Provider
    from pi2py.tools import Tool

__all__ = ("Attempt", "Cache", "Harness", "HarnessError", "NodeContext", "NodeKey", "Run", "Usage")

type AnyStep = Step[Any, Any, Any, Any]
type NodeFn = Callable[..., Any]
"""``fn(ctx)`` or ``async fn(ctx)``; the return value is the node's output."""
type Prompt = str | Callable[["NodeContext[Any, Any]"], str]
type OutputType = type[BaseModel] | None


class HarnessError(Pi2pyError):
    """A harness-level problem: unknown node, missing model."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def jsonable(value: Any) -> Any:
    """Pydantic models as plain JSON data; anything else unchanged."""
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value


@dataclass(frozen=True)
class NodeKey:
    """What decides a node's output: the node, its inputs, the state and the model."""

    node_id: str
    inputs: Any
    state: Any
    model: str | None

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {
                "node": self.node_id,
                "inputs": jsonable(self.inputs),
                "state": jsonable(self.state),
                "model": self.model,
            },
            sort_keys=True,
            default=str,
        )
        return sha256(payload.encode()).hexdigest()


class Cache(Protocol):
    """A store of node outputs keyed by :class:`NodeKey`.

    ``load`` returns the output saved under ``key`` or ``None`` for a miss; a
    node whose output is ``None`` is never cached. A hit returns the saved
    output without executing the node, so cached nodes must be pure:
    function-node side effects (``ctx.state`` mutations, ``ctx.emit``) do
    not replay on a hit.
    """

    def load(self, key: NodeKey) -> Any: ...

    def save(self, key: NodeKey, output: Any) -> None: ...


@dataclass(frozen=True)
class Attempt:
    """One execution of one node."""

    seq: int
    node_id: str
    status: str
    inputs: Any
    model: str | None
    started_at: str = field(default_factory=_now)
    output: Any = None
    error: str | None = None
    usage: dict[str, Any] | None = None
    finished_at: str | None = None


@dataclass
class Run:
    """One execution of the graph: how it ended and every attempt it made."""

    id: int
    created_at: str = field(default_factory=_now)
    status: str = "running"
    output: Any = None
    error: str | None = None
    attempts: list[Attempt] = field(default_factory=list)

    def start(self, node_id: str, inputs: Any, model: str | None) -> Attempt:
        """Open the next attempt of ``node_id``."""
        attempt = Attempt(
            seq=len(self.attempts) + 1,
            node_id=node_id,
            status="running",
            inputs=inputs,
            model=model,
        )
        self.attempts.append(attempt)
        return attempt

    def finish(self, attempt: Attempt, **changes: Any) -> Attempt:
        """Record how ``attempt`` ended; returns the finished attempt."""
        done = replace(attempt, finished_at=_now(), **changes)
        self.attempts[attempt.seq - 1] = done
        return done

    @property
    def usage(self) -> Usage:
        """Summed token and cost usage across every attempt in this run."""
        total = Usage()
        for attempt in self.attempts:
            raw = attempt.usage
            if not raw:
                continue
            total += Usage(
                input_tokens=int(raw.get("input_tokens") or 0),
                output_tokens=int(raw.get("output_tokens") or 0),
                cache_read_tokens=int(raw.get("cache_read_tokens") or 0),
                cache_write_tokens=int(raw.get("cache_write_tokens") or 0),
                reasoning_tokens=int(raw.get("reasoning_tokens") or 0),
                total_tokens=int(raw.get("total_tokens") or 0),
                cost=float(raw.get("cost") or 0.0),
            )
        return total


@dataclass
class RunDeps:
    """Run-scoped state shared by every node of one run (pydantic-graph ``deps``)."""

    run: Run
    harness: Harness[Any, Any, Any]
    on_event: Callable[[dict[str, Any]], None] | None = None

    def emit(self, event: dict[str, Any]) -> None:
        """Tell the harness's listener (and any per-run listener) about an event."""
        payload = {"run_id": self.run.id, **event}
        listener = self.harness.on_event
        if listener is not None:
            listener(payload)
        if self.on_event is not None:
            self.on_event(payload)


class NodeContext[StateT = Any, InputT = Any]:
    """What a node receives: the run's ``state`` and its ``inputs``, plus ``ask``."""

    def __init__(
        self, state: StateT, inputs: InputT, deps: RunDeps, node_id: str, seq: int
    ) -> None:
        self.state = state
        self.inputs = inputs
        self.deps = deps
        self.node_id = node_id
        self.seq = seq
        self.usage = Usage()
        self._log = MessageLog()
        """One log per attempt: asks within an attempt append instead of restarting."""

    @property
    def run_id(self) -> int:
        return self.deps.run.id

    @property
    def settings(self) -> HarnessSettings:
        return self.deps.harness.settings

    def emit(self, event: dict[str, Any]) -> None:
        """Send a progress event about this attempt to ``harness.on_event``."""
        self.deps.emit({**event, "type": "attempt_event", "seq": self.seq, "node_id": self.node_id})

    async def ask(
        self,
        prompt: str,
        *,
        model: str | None = None,
        output: OutputType = None,
        provider: Provider | None = None,
        instructions: str | Sequence[str] | None = None,
        thinking_level: ThinkingLevel | None = None,
        skills: Sequence[str | Path] | None = None,
        session: bool | None = None,
        tools: Sequence[Tool] | None = None,
        max_tokens: int | None = None,
        mcp_servers: Sequence[McpServer] | None = None,
        run_timeout: float | None = None,
    ) -> Reply:
        cfg = self.settings.node(self.node_id).with_overrides(
            model=model,
            provider=provider,
            instructions=instructions,
            thinking_level=thinking_level,
            skills=skills,
            session=session,
            tools=list(tools) if tools is not None else None,
            max_tokens=max_tokens,
            mcp_servers=list(mcp_servers) if mcp_servers is not None else None,
            run_timeout=run_timeout,
        )
        if cfg.model is None:
            raise HarnessError(
                f"node {self.node_id!r} needs a model: pass model=, set [nodes.{self.node_id}] model,"
                " or HarnessSettings.model"
            )
        # session=True keeps one Agent per (run, node) so the node sees its own
        # earlier turns; otherwise every ask is a fresh agent.
        key = self.deps.harness._session_key(self.run_id, self.node_id) if cfg.session else None
        agent = await self.deps.harness._agent(cfg, key, node_id=self.node_id)
        log = self._log

        def patch(ops: list[dict[str, Any]]) -> None:
            for op in ops:
                self.deps.emit({"type": "attempt_messages", "seq": self.seq, **op})

        # structured output needs prompt(); otherwise stream() so viewers follow along live
        if output is not None:
            result = await agent.prompt(prompt, output_schema=output)
            patch(log.extend(result.new_messages))
        else:
            stream = agent.stream(prompt)
            async for event in stream:
                patch(log.feed(event))
            result = stream.output
        self.usage = self.usage + result.usage
        return result


class Harness[StateT: BaseModel | None, OutputT, InputT = Any]:
    """Builds the graph and keeps every run with its attempts in memory."""

    def __init__(
        self,
        *,
        state_type: type[StateT] | None = None,
        output_type: type[OutputT] | None = None,
        input_type: type[InputT] | None = None,
        name: str = "graph",
        settings: HarnessSettings | None = None,
        process: ProcessHandle | None = None,
        cache: Cache | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """``cache`` short-circuits a node whose :class:`NodeKey` was saved before (the
        attempt is then recorded as ``skipped``); ``on_event`` receives a dict for every
        attempt start/finish and run finish."""
        self.name = name
        self.on_event = on_event
        self._cache = cache
        self.settings = settings or HarnessSettings()
        self.state_type: type[StateT] = state_type or cast("type[StateT]", type(None))
        self._builder = GraphBuilder(
            name=name,
            state_type=self.state_type,
            deps_type=RunDeps,
            input_type=input_type or type(None),
            output_type=output_type or type(None),
            auto_instrument=False,
        )
        self._steps: dict[str, AnyStep] = {}
        self._graph: Graph[Any, Any, Any, Any] | None = None
        self._process: ProcessHandle | None = process
        self._agents: dict[str, Agent] = {}
        self._session_cfgs: dict[str, NodeSettings] = {}
        self._agent_lock = asyncio.Lock()
        self._registry = self.settings.registry()
        self._runs: list[Run] = []

    # -- defining nodes --------------------------------------------------------

    def step(self, fn: NodeFn | None = None, *, node_id: str | None = None) -> Any:
        """Register ``fn(ctx)`` as a function node; usable as ``@h.step`` or ``@h.step(node_id=…)``."""

        def register(f: NodeFn, nid: str) -> AnyStep:
            step = self._builder.step(cast("Any", self._recorded(nid, f, None)), node_id=nid)
            self._steps[nid] = step
            return step

        if fn is not None:
            return register(fn, node_id or getattr(fn, "__name__", "node"))
        return lambda f: register(f, node_id or getattr(f, "__name__", "node"))

    def ai(
        self,
        node_id: str,
        prompt: Prompt,
        *,
        output: OutputType = None,
        model: str | None = None,
        provider: Provider | None = None,
        instructions: str | Sequence[str] | None = None,
        skills: Sequence[str | Path] | None = None,
        thinking_level: ThinkingLevel | None = None,
        session: bool | None = None,
        tools: Sequence[Tool] | None = None,
        max_tokens: int | None = None,
        mcp_servers: Sequence[McpServer] | None = None,
        run_timeout: float | None = None,
    ) -> AnyStep:
        """An AI node: formats ``prompt``, calls the model, returns the reply.

        ``output`` unset → the reply text; a pydantic model → its validated instance.
        A string ``prompt`` is formatted with ``{state}`` / ``{inputs}``; a callable
        receives the :class:`NodeContext`. ``session`` unset lets the node's
        settings decide; ``session=True`` keeps one conversation for this node
        across the ``ask`` calls of a run.
        """

        async def node(ctx: NodeContext[StateT, InputT]) -> Any:
            text = (
                prompt(ctx)
                if callable(prompt)
                else prompt.format(state=ctx.state, inputs=ctx.inputs)
            )
            result = await ctx.ask(
                str(text),
                model=model,
                output=output,
                provider=provider,
                instructions=instructions,
                skills=skills,
                thinking_level=thinking_level,
                session=session,
                tools=tools,
                max_tokens=max_tokens,
                mcp_servers=mcp_servers,
                run_timeout=run_timeout,
            )
            return result.structured_output if output is not None else result.content

        step = cast(
            "AnyStep",
            self._builder.step(
                cast(
                    "Any",
                    self._recorded(
                        node_id,
                        node,
                        model or self.settings.node(node_id).model or self.settings.model,
                    ),
                ),
                node_id=node_id,
            ),
        )
        self._steps[node_id] = step
        return step

    def _recorded(
        self, node_id: str, fn: NodeFn, model: str | None
    ) -> Callable[[StepContext[Any, RunDeps, Any]], Any]:
        cache = self._cache

        async def inner(ctx: StepContext[Any, RunDeps, Any]) -> Any:
            deps = ctx.deps
            attempt = deps.run.start(node_id, ctx.inputs, model)
            deps.emit({"type": "attempt_started", **asdict(attempt)})
            key = NodeKey(node_id, ctx.inputs, ctx.state, model)
            cached = cache.load(key) if cache is not None else None
            if cached is not None:
                skipped = deps.run.finish(attempt, status="skipped", output=cached)
                deps.emit({"type": "attempt_finished", **asdict(skipped)})
                return cached
            node_ctx = NodeContext(ctx.state, ctx.inputs, deps, node_id, attempt.seq)
            try:
                out = fn(node_ctx)
                if inspect.isawaitable(out):
                    out = await out
            except BaseException as e:
                error = f"{type(e).__name__}: {e}"
                failed = deps.run.finish(attempt, status="error", error=error)
                deps.emit({"type": "attempt_finished", **asdict(failed)})
                raise
            done = deps.run.finish(
                attempt, status="completed", output=out, usage=node_ctx.usage.as_dict()
            )
            deps.emit({"type": "attempt_finished", **asdict(done)})
            if cache is not None and out is not None:
                cache.save(key, out)
            return out

        return inner

    # -- wiring ----------------------------------------------------------------

    @property
    def start_node(self) -> Any:
        return self._builder.start_node

    @property
    def end_node(self) -> Any:
        return self._builder.end_node

    def node(self, node_id: str) -> AnyStep:
        try:
            return self._steps[node_id]
        except KeyError as e:
            raise HarnessError(f"unknown node {node_id!r}; known: {sorted(self._steps)}") from e

    def add(self, *edges: Any) -> None:
        self._builder.add(*edges)

    def edge_from(self, *sources: Any) -> Any:
        return self._builder.edge_from(
            *(self.node(s) if isinstance(s, str) else s for s in sources)
        )

    def match(self, type_: Any) -> Any:
        return self._builder.match(type_)

    def decision(self, *, node_id: str | None = None) -> Any:
        """Create a conditional decision node on the underlying graph builder."""
        return self._builder.decision(node_id=node_id)

    def route(
        self,
        source: str | AnyStep,
        branches: Mapping[str, str | AnyStep | None],
        *,
        node_id: str | None = None,
    ) -> None:
        """Route a node's string output to target nodes (``None`` routes to ``end_node``)."""
        src = self.node(source) if isinstance(source, str) else source
        route_id = node_id or f"{source if isinstance(source, str) else src.id}_route"
        decision = self._builder.decision(node_id=route_id)
        for key, target in branches.items():
            destination = (
                self.end_node
                if target is None
                else (self.node(target) if isinstance(target, str) else target)
            )
            branch = (
                self._builder.match(str, matches=lambda value, expected=key: value == expected)
                .label(key)
                .to(destination)
            )
            decision = decision.branch(branch)
        self.add(self.edge_from(src).to(decision))

    def chain(self, *nodes: str | AnyStep) -> None:
        """Wire ``start_node → nodes[0] → … → nodes[-1] → end_node`` in order."""
        resolved = [self.node(n) if isinstance(n, str) else n for n in nodes]
        self.add(
            *(
                self.edge_from(a).to(b)
                for a, b in pairwise((self.start_node, *resolved, self.end_node))
            )
        )

    def build(self) -> Graph[Any, RunDeps, InputT, OutputT]:
        if self._graph is None:
            self._graph = self._builder.build()
        return self._graph

    @property
    def node_ids(self) -> list[str]:
        """Every registered node id, in definition order."""
        return list(self._steps)

    def render(self, **kwargs: Any) -> str:
        """Mermaid diagram of the graph; forwards options such as ``title`` and ``direction``."""
        return self.build().render(**kwargs)

    # -- running ---------------------------------------------------------------

    async def run(
        self,
        inputs: InputT | None = None,
        *,
        state: StateT | None = None,
        verbose: bool = False,
        console: Console | None = None,
    ) -> Run:
        """Execute the graph once; the returned :class:`Run` holds every attempt.

        ``verbose=True`` prints every node's progress to ``console`` (default:
        stdout) as it runs.
        """
        run = Run(id=len(self._runs) + 1)
        self._runs.append(run)
        printer = HarnessPrinter(self, console=console) if verbose else None
        deps = RunDeps(run, self, on_event=printer.handle if printer is not None else None)
        if state is None and self.state_type is not type(None):
            state = self.state_type()
        try:
            try:
                async with self.build().iter(
                    state=state, deps=deps, inputs=cast("InputT", inputs)
                ) as graph_run:
                    batch = await graph_run.next()
                    while not isinstance(batch, EndMarker):
                        batch = await graph_run.next()
                run.status, run.output = "completed", batch.value
                deps.emit({"type": "run_finished", "status": "completed", "output": run.output})
            except BaseException as e:
                run.status, run.error = "failed", f"{type(e).__name__}: {e}"
                deps.emit({"type": "run_finished", "status": "failed", "error": run.error})
                raise
        finally:
            if printer is not None:
                printer.close()
            self._drop_session_agents(run.id)
        return run

    def runs(self) -> list[Run]:
        """Every run of this harness so far, oldest first."""
        return list(self._runs)

    async def aclose(self) -> None:
        """Close the sidecar process if one was started."""
        if self._process is None:
            return
        process, self._process = self._process, None
        self._agents.clear()  # they hold that process
        self._session_cfgs.clear()
        await process.close()

    async def __aenter__(self) -> Harness[StateT, OutputT, InputT]:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- internals -------------------------------------------------------------

    async def _agent(
        self, options: NodeSettings, session_key: str | None, *, node_id: str | None = None
    ) -> Agent:
        """The agent for one node call; a session key hands back the agent
        that already holds that conversation — but only if the ask's resolved
        configuration still matches the one the agent was built with."""
        async with self._agent_lock:
            if isinstance(self._process, PiProcess) and not self._process.alive:
                dead, self._process = self._process, None
                self._agents.clear()
                self._session_cfgs.clear()
                await dead.close()
            if session_key is not None:
                cached = self._agents.get(session_key)
                if cached is not None:
                    conflicts = [
                        name
                        for name in (
                            "model",
                            "provider",
                            "instructions",
                            "skills",
                            "thinking_level",
                            "max_tokens",
                            "tools",
                            "mcp_servers",
                            "run_timeout",
                        )
                        if getattr(options, name) != getattr(self._session_cfgs[session_key], name)
                    ]
                    if conflicts:
                        raise HarnessError(
                            f"session agent {session_key!r} already runs a different"
                            f" {', '.join(conflicts)}; a session agent keeps its first"
                            " configuration — drop the overrides or pass session=False"
                        )
                    return cached
            if self._process is None:
                self._process = PiProcess(
                    node_path=self.settings.node_path, sidecar_dir=self.settings.sidecar_dir
                )
                try:
                    await self._process.start()
                except BaseException:
                    self._process = None
                    raise
            extra: dict[str, Any] = {}
            if options.structured_retries is not None:
                extra["structured_retries"] = options.structured_retries
            agent = Agent(
                model=cast("str", options.model),
                provider=options.provider,
                registry=self._registry,
                instructions=options.instructions,
                skills=options.skills or None,
                include_default_skills=bool(options.include_default_skills),
                thinking_level=options.thinking_level,
                run_timeout=options.run_timeout,
                process=self._process,
                mcp_servers=options.mcp_servers or [],
                tools=options.tools or (),
                max_tokens=options.max_tokens,
                audit_dir=options.audit_dir,
                extensions=options.extensions or None,
                cwd=options.cwd,
                name=node_id,
                **extra,
            )
            if session_key is not None:
                self._agents[session_key] = agent
                self._session_cfgs[session_key] = options
            return agent

    def _drop_session_agents(self, run_id: int) -> None:
        """Sessions are per-run: forget this run's session agents once it ends."""
        prefix = f"{run_id}:"
        for key in [k for k in self._agents if k.startswith(prefix)]:
            del self._agents[key]
            del self._session_cfgs[key]

    @staticmethod
    def _session_key(run_id: int, node_id: str) -> str:
        return f"{run_id}:{node_id}"
