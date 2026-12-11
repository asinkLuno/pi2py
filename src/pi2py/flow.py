"""Static pi-agent flows on top of pydantic-graph.

A *flow* is a set of ``BaseNode`` subclasses whose edges come from the
return annotation of each node's ``run`` method — pydantic-graph reads those
hints at build time, so the graph is the code and needs no separate wiring
step. Each pi call is one :func:`ask`: it builds an :class:`Agent` from the
flow's :class:`PiDeps`, runs the prompt, and hands back the ``RunOutput`` for
the node to fold into ``ctx.state``.

:class:`Flow` adds the three things pydantic-graph leaves to the caller:
entry wiring (``add_edge(start_node, First)``), a synchronous ``run`` with
per-node progress, and Mermaid rendering (``stateDiagram-v2``) for docs.

pydantic-graph is an optional dependency::

    uv add "pi2py[flow]"
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Self, cast

from rich.console import Console

from pi2py.agent import Agent, McpServer, RunOutput, ThinkingLevel
from pi2py.config import (
    DEFAULT_THINKING_LEVELS,
    NodeConfig,
    parse_runtime_overrides,
    resolve_node_config,
)
from pi2py.render_flow import summary_line
from pi2py.session import JsonlSessionRecorder
from pi2py.transport import PiProcess

try:
    from pydantic_graph import BaseNode, Graph, GraphBuilder, GraphRunContext
    from pydantic_graph._utils import run_until_complete
except ModuleNotFoundError as exc:  # pragma: no cover - missing extra
    raise ImportError("pi2py.flow needs pydantic-graph: uv add 'pi2py[flow]'") from exc

__all__ = ("Flow", "PiDeps", "ask")

_now_ms = lambda: int(time.time() * 1000)

_current_recorder: ContextVar[JsonlSessionRecorder | None] = ContextVar(
    "pi2py_session_recorder", default=None
)
"""The recorder of the flow run currently executing in this context."""
_current_round: ContextVar[int] = ContextVar("pi2py_step_round", default=0)
"""Review-loop round the current step belongs to (nodes may set it)."""
_current_transition: ContextVar[str] = ContextVar(
    "pi2py_step_transition", default=""
)
"""Edge the previous step took (set by Flow between steps); informational."""

Direction = Literal["TB", "LR", "RL", "BT"]
"""Mermaid state-diagram direction (``TB`` top-bottom, ``LR`` left-right)."""


@dataclass(kw_only=True)
@dataclass(kw_only=True)
class PiDeps:
    """Flow-wide pi configuration, shared by every node.

    ``model``/``provider`` are what :class:`Agent` takes (``provider`` is a
    models.json custom-provider entry). Every field can be overridden per
    :func:`ask` call; the agent settings that are not overridden fall back to
    these. ``node_configs`` (layer 2) and ``runtime_overrides`` (layer 3)
    sit on top of these defaults — see :func:`~pi2py.config.resolve_node_config`.
    """

    model: str
    provider: Mapping[str, object]
    process: PiProcess | None = None
    """Sidecar process. ``Flow.run`` injects one shared process when unset."""
    thinking_level: ThinkingLevel | None = None
    mcp_servers: Sequence[McpServer] | None = None
    audit_dir: str | Path | None = None
    providers: Mapping[str, Mapping[str, object]] | None = None
    """Named provider registry (models.json entries), keyed by provider id."""
    node_configs: Mapping[str, NodeConfig] | None = None
    """Layer-2 per-node config: ``{"Plan": NodeConfig(thinking_level="high")}``."""
    runtime_overrides: Sequence[str] = ()
    """Layer-3 ``--set`` strings, e.g. ``("Plan.thinking=max",)``."""
    session_dir: str | Path | None = None
    """When set, every ``Flow.run`` records one JSONL session file there."""
    on_step: Callable[[dict[str, Any]], None] | None = None
    """Callback invoked with each step record as it is written."""


def ask(
    ctx: GraphRunContext[Any, PiDeps],
    prompt: str,
    *,
    instructions: str | Sequence[str] | None = None,
    skills: Sequence[str | Path] | None = None,
    name: str | None = None,
    node: str | None = None,
    model: str | None = None,
    provider: Mapping[str, object] | None = None,
    thinking_level: ThinkingLevel | None = None,
    mcp_servers: Sequence[McpServer] | None = None,
    audit_dir: str | Path | None = None,
) -> RunOutput:
    """Run one pi agent inside a node: one prompt in, one :class:`RunOutput` out.

    The agent is built per call but reuses ``ctx.deps.process`` — one sidecar
    for the whole flow — and ``name`` labels the audit log entry, so it is
    worth passing (it defaults to ``"run"``).

    ``node`` names the flow node this call belongs to (defaults to ``name``);
    it selects the layer-2/layer-3 config for this step and is what the
    session log's ``node`` field records. Explicit ``model``/``provider``/
    ``thinking_level`` arguments win over every config layer.

    When ``ctx.deps.session_dir`` is set the call is recorded as one ``step``
    line — effective config, timing, usage, transition — and ``on_step``
    fires with the record.
    """
    deps = ctx.deps
    if not isinstance(deps, PiDeps):
        raise TypeError(
            "flow nodes need PiDeps as graph deps; "
            "pass Flow.run(..., deps=PiDeps(model=..., provider=...))"
        )
    node_name = node or name or "run"
    overrides = parse_runtime_overrides(deps.runtime_overrides)
    effective = resolve_node_config(
        node_name,
        defaults=NodeConfig(
            provider=str(deps.provider.get("id", "default")),
            model=deps.model,
            thinking_level=deps.thinking_level or "default",
        ),
        node_configs=dict(deps.node_configs or {}),
        runtime_overrides=overrides,
    )

    # Explicit ask() arguments sit above every config layer.
    cfg_model = model or effective.model or deps.model
    cfg_provider = provider
    if cfg_provider is None:
        provider_id = effective.provider_id
        if provider_id and str(deps.provider.get("id", "")) != provider_id:
            named = (deps.providers or {}).get(provider_id)
            cfg_provider = dict(named) if named else deps.provider
        else:
            cfg_provider = deps.provider
    cfg_thinking = thinking_level
    if cfg_thinking is None:
        raw_level = effective.thinking_level
        if raw_level in DEFAULT_THINKING_LEVELS:
            cfg_thinking = cast("ThinkingLevel", raw_level)
        else:
            cfg_thinking = deps.thinking_level

    started_at = _now_ms()
    recorder = _current_recorder.get()
    error: BaseException | None = None
    output: RunOutput | None = None
    try:
        agent = Agent(
            model=cfg_model,
            provider=cfg_provider,
            instructions=instructions,
            skills=skills,
            mcp_servers=mcp_servers if mcp_servers is not None else deps.mcp_servers,
            thinking_level=cfg_thinking if isinstance(cfg_thinking, str) else None,
            name=name,
            audit_dir=audit_dir or deps.audit_dir,
            process=deps.process,
        )
        output = agent.run(prompt)
        return output
    except BaseException as exc:
        error = exc
        raise
    finally:
        finished_at = _now_ms()
        if recorder is not None:
            usage = output.usage if output is not None else None
            record = recorder.record_step(
                node=node_name,
                round_=_current_round.get(),
                started_at=started_at,
                finished_at=finished_at,
                effective_config={
                    "providerId": effective.provider_id,
                    "model": cfg_model,
                    "thinkingLevel": (
                        cfg_thinking
                        if isinstance(cfg_thinking, str)
                        else "default"
                    ),
                },
                transition=_current_transition.get(""),
                instructions=(
                    instructions
                    if isinstance(instructions, str) or instructions is None
                    else "\n".join(instructions)
                ),
                prompt=prompt,
                output=output.content if output is not None else "",
                usage={
                    k: v
                    for k, v in (usage or {}).items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                },
                status="error" if error is not None else "ok",
                error=None if error is None else repr(error),
            )
            if output is not None:
                output.elapsed_ms = finished_at - started_at
                output.session_path = recorder.path
            if deps.on_step is not None:
                deps.on_step(record)

class Flow[StateT, OutT]:
    """A pydantic-graph graph of pi nodes, built from node return annotations.

    ``flow.add(First, Second, ...)`` registers nodes; the **first** one is the
    entry. Edges are discovered from
    each node's ``run`` return hint (``NextNode | End[OutT]``), so a node
    reachable only through an annotation does not need to be added.

    ``render()`` returns a Mermaid ``stateDiagram-v2``; ``run()`` executes the
    graph synchronously and prints one line per node.
    """

    def __init__(
        self,
        *,
        state_type: type[StateT],
        output_type: type[OutT],
        name: str | None = None,
    ) -> None:
        self._state_type = state_type
        self._output_type = output_type
        self._name = name
        self._nodes: list[type[BaseNode[StateT, PiDeps, Any]]] = []
        self._graph: Graph[StateT, PiDeps, Any, OutT] | None = None

    def add(self, *nodes: type[BaseNode[StateT, PiDeps, Any]]) -> Self:
        """Register nodes; the first added node becomes the entry node."""
        if self._graph is not None:
            raise RuntimeError("Flow already built; create a new Flow to add nodes")
        self._nodes.extend(nodes)
        return self

    def build(self) -> Graph[StateT, PiDeps, Any, OutT]:
        """Wire the graph from its first node (idempotent) and return it."""
        if self._graph is None:
            self._graph = self._wire(self._first())
        return self._graph

    def _first(self) -> type[BaseNode[StateT, PiDeps, Any]]:
        if not self._nodes:
            raise ValueError("Flow has no nodes; call flow.add(...) first")
        return self._nodes[0]

    def _wire(
        self, entry: type[BaseNode[StateT, PiDeps, Any]]
    ) -> Graph[StateT, PiDeps, Any, OutT]:
        """Build the graph with ``[*] --> entry``.

        pydantic-graph only accepts an ``inputs`` node that sits right after
        the start node, so resuming elsewhere means wiring the start edge to
        that node; every other edge comes from the return annotations. The
        nodes before ``entry`` are then unreachable from the start on purpose,
        so structure validation is dropped unless ``entry`` is the first node.
        """
        builder = GraphBuilder(
            name=self._name,
            state_type=self._state_type,
            deps_type=PiDeps,
            output_type=self._output_type,
        )
        builder.add_edge(builder.start_node, cast(Any, entry))
        builder.add_reachable(*self._nodes)
        return builder.build(validate_graph_structure=entry is self._first())

    def render(
        self,
        *,
        title: str | None = None,
        path: str | Path | None = None,
        direction: Direction | None = None,
    ) -> str:
        """Return the Mermaid diagram; ``path`` also writes it (e.g. ``.mmd``).

        Paste the text into a Markdown ```mermaid fence — GitHub and the
        mkdocs material theme render it — or write ``.mmd`` and open it with
        any Mermaid viewer. Rendering is static: no account, no server.
        """
        text = self.build().render(title=title or self._name, direction=direction)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            body = text if text.endswith("\n") else f"{text}\n"
            target.write_text(body, encoding="utf-8")
        return text

    def run(
        self,
        state: StateT,
        *,
        deps: PiDeps | None = None,
        verbose: bool = True,
        console: Console | None = None,
        entry: BaseNode[StateT, PiDeps, Any] | None = None,
    ) -> OutT:
        """Run the flow to its ``End`` and return its data.

        ``deps`` supplies model/provider; when it has no ``process``, a sidecar
        is spawned for the run and closed afterwards, so every node shares one
        process. ``verbose`` prints ``▸ Node`` per step with a spinner while
        the model works — a flow is mostly waiting, and silence looks hung.
        ``entry`` starts at that node instead of the first one, skipping what
        precedes it — for resuming a flow whose earlier steps already ran.
        """

        graph = self.build() if entry is None else self._wire(type(entry))
        if deps is None:
            raise TypeError("Flow.run needs deps=PiDeps(model=..., provider=...)")
        owns_process = deps.process is None
        if owns_process:
            proc = PiProcess()
            proc.start()
            deps = replace(deps, process=proc)
        owns_session = deps.session_dir is not None
        recorder: JsonlSessionRecorder | None = None
        if owns_session and _current_recorder.get() is None:
            recorder = JsonlSessionRecorder(
                deps.session_dir,
                flow_name=self._name or "flow",
                model=deps.model,
                default_thinking_level=deps.thinking_level or "default",
                runtime_overrides=list(deps.runtime_overrides),
            )
            token = _current_recorder.set(recorder)
            token = _current_recorder.set(recorder)
        run_console = console or Console(quiet=not verbose)
        status = "ok"
        total_usage = {"input": 0, "output": 0, "total": 0}

        def _step_total(step: dict[str, Any]) -> None:
            Flow._accumulate(total_usage, step)
            if run_console.is_terminal and verbose:
                run_console.print(summary_line(step))
            if deps.on_step is not None:
                deps.on_step(step)

        try:
            result = _drive(
                graph,
                state,
                replace(deps, on_step=_step_total),
                entry if entry is not None else self._nodes[0](),
                console=run_console,
            )
        except BaseException:
            status = "error"
            raise
        finally:
            if recorder is not None:
                rounds = getattr(state, "rounds", 0)
                recorder.finish(
                    total_usage=total_usage,
                    rounds=int(rounds) if isinstance(rounds, (int, float)) else 0,
                    status=status,
                )
                _current_recorder.reset(token)
            if owns_process and deps.process is not None:
                deps.process.close()
        return result

    @staticmethod
    def _accumulate(total_usage: dict[str, int], step: dict[str, Any]) -> None:
        """Sum step usage into the run total (ints only, booleans excluded)."""
        for key, acc in total_usage.items():
            value = (step.get("usage") or {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_usage[key] = int(acc + value)


def _drive[StateT, OutT](
    graph: Graph[StateT, PiDeps, Any, OutT],
    state: StateT,
    deps: PiDeps,
    entry: BaseNode[StateT, PiDeps, Any],
    *,
    console: Console,
) -> OutT:
    """Step the graph task by task so each node can be announced.

    ``graph.run_sync`` would work, but it hides which node is running — with
    minutes-long model calls, that is the one thing worth printing.
    """

    async def walk() -> OutT:
        async with graph.iter(state=state, deps=deps, inputs=entry) as run:
            while isinstance(run.next_task, list):
                names = ", ".join(_label(t) for t in run.next_task)
                started = time.monotonic()
                status = (
                    console.status(f"▸ {names}", spinner="dots")
                    if names
                    else nullcontext()
                )
                with status:
                    await run.next()
                console.print(
                    f"[bold cyan]▸ {names}[/] [dim]{time.monotonic() - started:.1f}s[/]"
                )
            return cast("OutT", run.output)

    return run_until_complete(walk())


def _label(task: Any) -> str:
    """Node name for the progress line.

    The start hop carries the entry node instance as its input and runs that
    node in the same step, so it is labelled with the entry node's class —
    otherwise the first node never gets announced.
    """
    node_id = str(task.node_id)
    return type(task.inputs).__name__ if node_id == "__start__" else node_id
