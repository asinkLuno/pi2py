"""Graph orchestration on pydantic-graph: every node is a function node or an AI node,
every execution is an attempt in the :class:`RunStore`, and any run can be rerun
from any node.

.. code-block:: python

    class State(BaseModel):
        topic: str = ""

    h = Harness(state_type=State, output_type=Report, store="runs.db")

    @h.step
    def collect(ctx) -> str:
        ctx.artifact("notes.txt", f"notes on {ctx.state.topic}", media_type="text/plain")
        return "raw notes"

    draft = h.ai("draft", "Write about {inputs}")
    score = h.ai("score", "Rate the draft", output=Score)

    h.add(h.start_node → collect, collect → draft, draft → score, score → h.end_node)

    result = h.run(State(topic="graphs"))
    h.rerun(result.run_id, from_node="draft", set_model={"draft": "other/model"})
"""

import asyncio
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, TypeAdapter
from pydantic_graph import EndMarker, Graph, GraphBuilder, GraphTaskRequest, Step, StepContext

from pi2py.agent import Agent, McpServer, Reply
from pi2py.transport import PiProcess, ProcessHandle

from .config import HarnessSettings
from .db import ArtifactRecord, AttemptRecord, RunRecord, RunStore, dumps, loads
from .messages import MESSAGES_ARTIFACT, MessageLog
from .print import HarnessPrinter

if TYPE_CHECKING:
    from pathlib import Path

    from pi2py.config import ThinkingLevel
    from pi2py.harness.server import HarnessServer
    from pi2py.model import Provider

__all__ = (
    "ArtifactRecord",
    "AttemptRecord",
    "Harness",
    "HarnessError",
    "NodeContext",
    "RunRecord",
    "RunResult",
    "Usage",
)

type AnyStep = Step[Any, Any, Any, Any]
type NodeFn = Callable[..., Any]
"""``fn(ctx)`` or ``async fn(ctx)``; the return value is the node's output."""
type Prompt = str | Callable[["NodeContext[Any, Any]"], str]
type OutputType = type[BaseModel] | None

_ANY = TypeAdapter(Any)
_AT = "application/octet-stream"


class HarnessError(Exception):
    """A harness-level problem: unknown node, nothing to rerun, missing model."""


@dataclass(frozen=True)
class RunResult:
    """Outcome of one run: the end node's value plus every attempt it recorded."""

    run_id: int
    status: str
    output: Any
    attempts: list[AttemptRecord]


@dataclass
class Usage:
    """Token counters summed over every AI call of one attempt."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0

    def add(self, usage: Any) -> None:
        if usage is not None:
            self.input_tokens += int(usage.input_tokens)
            self.output_tokens += int(usage.output_tokens)
            self.cost += float(usage.cost)

    def as_dict(self) -> dict[str, float]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost": self.cost,
        }


@dataclass
class RunDeps:
    """Run-scoped state shared by every node of one run (pydantic-graph ``deps``)."""

    run_id: int
    store: RunStore
    harness: Harness[Any, Any, Any]
    seq: int = 0
    model_overrides: dict[str, str] = field(default_factory=dict)
    retry_of: dict[str, int] = field(default_factory=dict)
    """node id → the failed attempt an in-place retry starts from."""

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def take_retry(self, node_id: str) -> int | None:
        return self.retry_of.pop(node_id, None)

    def emit(self, event: dict[str, Any]) -> None:
        """Tell the harness's listener about something that just got recorded."""
        listener = self.harness.on_event
        if listener is not None:
            event = {"run_id": self.run_id, **event}
            listener(event)


class NodeContext[StateT = Any, InputT = Any]:
    """What a node receives: ``state``, ``inputs``, and attempt-bound ``ask``/``artifact``."""

    state: StateT
    inputs: InputT
    deps: RunDeps
    node_id: str
    attempt_id: int
    usage: Usage

    def __init__(
        self, state: StateT, inputs: InputT, deps: RunDeps, node_id: str, attempt_id: int
    ) -> None:
        self.state = state
        self.inputs = inputs
        self.deps = deps
        self.node_id = node_id
        self.attempt_id = attempt_id
        self.usage = Usage()

    @property
    def run_id(self) -> int:
        return self.deps.run_id

    @property
    def settings(self) -> HarnessSettings:
        return self.deps.harness.settings

    def artifact(self, name: str, content: bytes | str, *, media_type: str = _AT) -> str:
        """Persist ``content`` under this attempt; the same name replaces the link."""
        return self.deps.store.save_artifact(self.attempt_id, name, content, media_type=media_type)

    def emit(self, event: dict[str, Any]) -> None:
        """Send a progress event about this attempt to ``harness.on_event`` (and the web UI)."""
        self.deps.emit({"type": "attempt_event", "node_id": self.node_id, **event})

    def ask(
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
    ) -> Reply:
        """One AI call; the node's config supplies anything left as ``None``."""
        # a sync node runs on the loop's thread, so the coroutine needs its own loop
        # a sync step runs on the loop's thread, so the coroutine needs a
        # thread (and loop) of its own
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                lambda: asyncio.run(
                    self.aask(
                        prompt,
                        model=model,
                        output=output,
                        provider=provider,
                        instructions=instructions,
                        thinking_level=thinking_level,
                        skills=skills,
                        session=session,
                    )
                )
            ).result()

    async def aask(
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
    ) -> Reply:
        cfg = self.settings.node(self.node_id)
        model = self.deps.model_overrides.get(
            self.node_id, model or cfg.model or self.settings.model
        )
        if model is None:
            raise HarnessError(
                f"node {self.node_id!r} needs a model: pass model=, set [nodes.{self.node_id}] model,"
                " or HarnessSettings.model"
            )
        # session=True keeps one Agent per (run lineage, node) so the node
        # sees its own earlier turns; otherwise every ask is a fresh agent.
        key = (
            self.deps.harness._session_key(self.run_id, self.node_id)
            if (session if session is not None else cfg.session)
            else None
        )
        agent = self.deps.harness._agent(
            model,
            provider if provider is not None else cfg.provider,
            instructions if instructions is not None else cfg.instructions,
            skills if skills is not None else cfg.skills,
            thinking_level or cfg.thinking_level or self.settings.thinking_level,
            cfg.run_timeout or self.settings.run_timeout,
            cfg.mcp_servers if cfg.mcp_servers is not None else self.settings.mcp_servers,
            key,
        )
        log = MessageLog()

        def patch(ops: list[dict[str, Any]]) -> None:
            for op in ops:
                self.emit({"type": "attempt_messages", "attempt_id": self.attempt_id, **op})

        def plain() -> Reply:
            result = agent.prompt(prompt, output_schema=output)
            patch(log.extend(result.new_messages))
            return result

        def streamed() -> Reply:
            stream = agent.stream(prompt)
            for event in stream:
                patch(log.feed(event))
            return stream.output

        # structured output needs run(); otherwise stream() so viewers follow along live
        result = await asyncio.to_thread(plain if output is not None else streamed)
        self.usage.add(result.usage)
        self.artifact("response", result.content, media_type="text/markdown")
        self.deps.store.save_artifact(
            self.attempt_id, MESSAGES_ARTIFACT, dumps(log.messages), media_type="application/json"
        )
        return result


class Harness[StateT: BaseModel | None, OutputT, InputT = Any]:
    """Builds the graph, records every attempt, and replays runs from any node."""

    def __init__(
        self,
        *,
        state_type: type[StateT] | None = None,
        output_type: type[OutputT] | None = None,
        input_type: type[InputT] | None = None,
        name: str = "graph",
        settings: HarnessSettings | None = None,
        store: RunStore | str | Path | None = None,
        process: ProcessHandle | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """``on_event`` receives a dict for every attempt start/finish and run finish
        (see :meth:`serve`)."""
        self.name = name
        self.on_event = on_event
        self.settings = settings or HarnessSettings()
        self.state_type: type[StateT] = state_type or cast("type[StateT]", type(None))
        self.store = (
            store
            if isinstance(store, RunStore)
            else RunStore(
                store or self.settings.db_path,
                blob_dir=self.settings.blob_dir,
                blob_threshold=self.settings.blob_threshold,
            )
        )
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
        session: bool = False,
    ) -> AnyStep:
        """An AI node: formats ``prompt``, calls the model, returns the reply.

        ``output`` unset → the reply text; a pydantic model → its validated instance.
        A string ``prompt`` is formatted with ``{state}`` / ``{inputs}``; a callable
        receives the :class:`NodeContext`. ``session=True`` keeps a multi-turn
        conversation for this node across runs with the same ``run_id`` lineage.
        """

        async def node(ctx: NodeContext[StateT, InputT]) -> Any:
            text = (
                prompt(ctx)
                if callable(prompt)
                else prompt.format(state=ctx.state, inputs=ctx.inputs)
            )
            result = await ctx.aask(
                str(text),
                model=model,
                output=output,
                provider=provider,
                instructions=instructions,
                skills=skills,
                thinking_level=thinking_level,
                session=session,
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
        async def inner(ctx: StepContext[Any, RunDeps, Any]) -> Any:
            deps = ctx.deps
            state_before = (
                ctx.state.model_dump(mode="json") if isinstance(ctx.state, BaseModel) else None
            )
            attempt_id = deps.store.start_attempt(
                deps.run_id,
                seq=deps.next_seq(),
                node_id=node_id,
                inputs=ctx.inputs,
                state_before=state_before,
                model=deps.model_overrides.get(node_id, model),
                parent_attempt_id=deps.take_retry(node_id),
            )
            deps.emit(
                {
                    "type": "attempt_started",
                    "attempt_id": attempt_id,
                    "seq": deps.seq,
                    "node_id": node_id,
                    "inputs": ctx.inputs,
                }
            )
            node_ctx = NodeContext(ctx.state, ctx.inputs, deps, node_id, attempt_id)
            try:
                out = fn(node_ctx)
                if inspect.isawaitable(out):
                    out = await out
            except BaseException as e:
                error = f"{type(e).__name__}: {e}"
                deps.store.finish_attempt(attempt_id, status="error", error=error)
                deps.emit(
                    {
                        "type": "attempt_finished",
                        "attempt_id": attempt_id,
                        "node_id": node_id,
                        "status": "error",
                        "error": error,
                    }
                )
                raise
            usage = node_ctx.usage.as_dict()
            deps.store.finish_attempt(attempt_id, status="completed", output=out, usage=usage)
            deps.emit(
                {
                    "type": "attempt_finished",
                    "attempt_id": attempt_id,
                    "node_id": node_id,
                    "status": "completed",
                    "output": out,
                    "usage": usage,
                }
            )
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

    def build(self) -> Graph[Any, RunDeps, InputT, OutputT]:
        if self._graph is None:
            self._graph = self._builder.build()
        return self._graph

    @property
    def node_ids(self) -> list[str]:
        """Every registered node id, in definition order."""
        return list(self._steps)

    def serve(self, *, port: int = 0) -> HarnessServer:
        """Serve the local UI (graph, runs, live node highlight) on ``http://127.0.0.1:<port>``.

        ``with h.serve() as (url, events): …``; ``port=0`` picks a free port.
        """
        from pi2py.harness.server import HarnessServer  # the UI server is an optional stop

        return HarnessServer(self, port=port)

    def render(self) -> str:
        """Mermaid diagram of the graph."""
        return self.build().render()

    # -- running ---------------------------------------------------------------

    def run(
        self, inputs: InputT | None = None, *, state: StateT | None = None, verbose: bool = False
    ) -> RunResult:
        """Execute the graph once and record every node as an attempt.

        ``verbose=True`` prints every node's progress to the terminal as it runs.
        """
        return asyncio.run(self.arun(inputs, state=state, verbose=verbose))

    async def arun(
        self, inputs: InputT | None = None, *, state: StateT | None = None, verbose: bool = False
    ) -> RunResult:
        run_id = self.store.create_run(self.name, inputs)
        return await self._execute(run_id, state, inputs, first=None, verbose=verbose)

    def rerun(
        self,
        run_id: int,
        *,
        from_node: str | None = None,
        patch_state: Mapping[str, Any] | None = None,
        patch_inputs: Any = None,
        set_model: Mapping[str, str] | None = None,
        verbose: bool = False,
    ) -> RunResult:
        """Rerun a recorded run, in place or as a child run.

        Without ``from_node``: the node whose last attempt failed is retried as a
        new attempt of the *same* run, then the graph continues from it.
        With ``from_node``: a child run is created (``parent_run_id`` set), the
        nodes before ``from_node`` are copied — not recomputed — and the graph
        continues from ``from_node`` with its recorded inputs and state snapshot.
        ``patch_state`` / ``patch_inputs`` replace those recorded values;
        ``set_model`` maps node ids to a model for the rest of this run.
        """
        return asyncio.run(
            self.arerun(
                run_id,
                from_node=from_node,
                patch_state=patch_state,
                patch_inputs=patch_inputs,
                set_model=set_model,
                verbose=verbose,
            )
        )

    async def arerun(
        self,
        run_id: int,
        *,
        from_node: str | None = None,
        patch_state: Mapping[str, Any] | None = None,
        patch_inputs: Any = None,
        set_model: Mapping[str, str] | None = None,
        verbose: bool = False,
    ) -> RunResult:
        attempts = self.store.list_attempts(run_id)
        target = _rerun_target(run_id, attempts, from_node)
        state = _patched_state(self.state_type, target.state_before, patch_state)
        inputs = target.inputs if patch_inputs is None else dumps(patch_inputs)
        if from_node is None:
            new_run = run_id
            self.store.mark_running(run_id)
            seq = attempts[-1].seq + 1
        else:
            new_run = self.store.create_run(
                self.name,
                loads(self.store.get_run(run_id).inputs),
                parent_run_id=run_id,
                from_node=from_node,
            )
            for a in attempts:
                if a.seq < target.seq:
                    self.store.copy_attempt(a.id, new_run, seq=a.seq)
            seq = target.seq
        request = GraphTaskRequest(
            node_id=cast("Any", target.node_id), inputs=loads(inputs), fork_stack=()
        )
        deps = RunDeps(
            new_run,
            self.store,
            self,
            seq=seq - 1,
            model_overrides=dict(set_model or {}),
            retry_of={target.node_id: target.id} if from_node is None else {},
        )
        return await self._execute(
            new_run, state, None, first=[request], deps=deps, verbose=verbose
        )

    async def _execute(
        self,
        run_id: int,
        state: StateT | None,
        inputs: InputT | None,
        *,
        first: Any,
        deps: RunDeps | None = None,
        verbose: bool = False,
    ) -> RunResult:
        deps = deps or RunDeps(run_id, self.store, self)
        with HarnessPrinter(self).installed(verbose):
            try:
                async with self.build().iter(
                    state=state, deps=deps, inputs=cast("InputT", inputs)
                ) as graph_run:
                    batch = await graph_run.next(first)
                    while not isinstance(batch, EndMarker):
                        batch = await graph_run.next()
                    output = batch.value
            except BaseException as e:
                error = f"{type(e).__name__}: {e}"
                self.store.finish_run(run_id, status="failed", error=error)
                deps.emit({"type": "run_finished", "status": "failed", "error": error})
                raise
            self.store.finish_run(run_id, status="completed", output=output)
            deps.emit({"type": "run_finished", "status": "completed", "output": output})
        return RunResult(run_id, "completed", output, self.store.list_attempts(run_id))

    # -- querying --------------------------------------------------------------

    def attempts(self, run_id: int) -> list[AttemptRecord]:
        return self.store.list_attempts(run_id)

    def messages(self, attempt_id: int) -> list[dict[str, Any]]:
        """The tidy messages an AI node exchanged during one attempt (empty for function nodes)."""
        record = self.store.artifact_named(attempt_id, MESSAGES_ARTIFACT)
        return json.loads(self.read(record)) if record is not None else []

    def lineage(self, run_id: int) -> list[AttemptRecord]:
        """Each node's result and the original attempt it came from (copies resolved)."""
        return self.store.lineage(run_id)

    def runs(self) -> list[RunRecord]:
        return self.store.list_runs(graph=self.name)

    def artifacts(self, run_id: int) -> list[ArtifactRecord]:
        return self.store.artifacts(run_id)

    def read(self, artifact: ArtifactRecord) -> bytes:
        return self.store.read_blob(artifact.sha256)

    def close(self) -> None:
        """Close the sidecar process if one was started, then the store."""
        if self._process is not None:
            self._process.close()
            self._process = None
            self._agents.clear()  # they hold the closed process
        self.store.close()

    def __enter__(self) -> Harness[StateT, OutputT, InputT]:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals -------------------------------------------------------------

    def _agent(
        self,
        model: str,
        provider: Provider | None,
        instructions: str | Sequence[str] | None,
        skills: Sequence[str | Path],
        thinking_level: ThinkingLevel | None,
        run_timeout: float | None,
        mcp_servers: Sequence[McpServer],
        session_key: str | None,
    ) -> Agent:
        """The agent for one node call; a session key hands back the agent
        that already holds that conversation."""
        if session_key is not None and session_key in self._agents:
            return self._agents[session_key]
        if self._process is None:
            self._process = PiProcess()
            self._process.start()
        agent = Agent(
            model=model,
            provider=provider or self.settings.provider,
            registry=self.settings.registry(),
            instructions=instructions,
            skills=list(skills) or None,
            thinking_level=thinking_level,
            run_timeout=run_timeout,
            process=self._process,
            mcp_servers=mcp_servers,
        )
        if session_key is not None:
            self._agents[session_key] = agent
        return agent

    @staticmethod
    def _session_key(run_id: int, node_id: str) -> str:
        return f"{run_id}:{node_id}"


def _rerun_target(
    run_id: int, attempts: Sequence[AttemptRecord], from_node: str | None
) -> AttemptRecord:
    if from_node is None:
        failed = [a for a in attempts if a.status == "error"]
        if not failed:
            raise HarnessError(f"run {run_id} has no failed attempt; pass from_node")
        return failed[-1]
    found = [a for a in attempts if a.node_id == from_node]
    if not found:
        raise HarnessError(f"run {run_id} has no attempt for node {from_node!r}")
    return found[-1]


def _patched_state(
    state_type: type[Any], recorded: str | None, patch: Mapping[str, Any] | None
) -> Any:
    data = loads(recorded)
    if data is None:
        return None
    if patch:
        data = {**data, **patch}
    return state_type.model_validate(data) if state_type is not type(None) else data
