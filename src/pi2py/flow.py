"""Static pi-agent flows — node classes plus return-annotation edges.

A *flow* is a set of :class:`BaseNode` subclasses whose edges come from the
return annotation of each node's ``run`` method, so the graph is the code and
needs no separate wiring step. Each pi call is one :func:`ask`: it builds an
:class:`Agent` from the flow's :class:`PiDeps`, runs the prompt, and hands
back the ``RunOutput`` for the node to fold into ``ctx.state``.

:class:`Flow` provides the entry wiring, a synchronous ``run`` with per-node
progress, structure validation, and Mermaid rendering (``stateDiagram-v2``)
for docs. Nodes are plain ``def run(self, ctx) -> NextNode | End[OutT]`` —
``ask()`` is a synchronous bridge call, so the executor is synchronous too.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Self, Union, get_args, get_origin, get_type_hints

from rich.console import Console

from pi2py.agent import Agent, McpServer, RunOutput, ThinkingLevel
from pi2py.render_flow import summary_line
from pi2py.session import JsonlSessionRecorder
from pi2py.transport import PiProcess

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pi2py.config import NodeConfig

__all__ = ("BaseNode", "End", "Flow", "PiDeps", "RunContext", "ask")


def _now_ms():
    return int(time.time() * 1000)


_current_recorder: ContextVar[JsonlSessionRecorder | None] = ContextVar(
    "pi2py_session_recorder", default=None
)
"""The recorder of the flow run currently executing in this context."""

_current_round: ContextVar[int] = ContextVar("pi2py_step_round", default=0)
"""Review-loop round the current step belongs to (nodes may set it)."""

_current_transition: ContextVar[str] = ContextVar("pi2py_step_transition", default="")
"""Edge the previous step took (set by Flow between steps); informational."""


Direction = Literal["TB", "LR", "RL", "BT"]
"""Mermaid state-diagram direction (``TB`` top-bottom, ``LR`` left-right)."""


@dataclass
class RunContext:
    """What a node's ``run`` receives: the shared state and deps.

    ``ask(ctx, ...)`` reads ``ctx.deps``; nodes read and write ``ctx.state``.
    """

    state: Any
    deps: PiDeps


class End[OutT]:
    """Terminal result: ``return End("the answer")`` ends the flow with that data."""

    __slots__ = ("data",)

    def __init__(self, data: OutT) -> None:
        self.data = data


class BaseNode[StateT, DepsT, OutT]:
    """One step of a flow.

    Subclass with the three type parameters (state, deps, output) and
    implement ``run``; its return annotation is the set of edges:
    ``-> NextNode | End[OutT]``. ``run`` may return another node instance to
    continue there, or an :class:`End` to finish.
    """

    def run(self, ctx: RunContext) -> Any:  # pragma: no cover - interface
        raise NotImplementedError("flow nodes must implement run(ctx)")


@dataclass(kw_only=True)
class PiDeps:
    """Flow-wide pi configuration, shared by every node.

    ``model``/``provider`` are what :class:`Agent` takes (``provider`` is a
    models.json custom-provider entry) — the defaults every node falls back
    to. ``node_configs`` holds per-node :class:`NodeConfig` overrides on top
    of them, and explicit :func:`ask` arguments sit above both.
    """

    model: str
    provider: Mapping[str, object]
    process: PiProcess | None = None
    """Sidecar process. ``Flow.run`` injects one shared process when unset."""
    thinking_level: ThinkingLevel | None = None
    mcp_servers: Sequence[McpServer] | None = None
    audit_dir: str | Path | None = None
    node_configs: Mapping[str, NodeConfig] | None = None
    """Per-node config: ``{"Plan": NodeConfig(thinking_level="high")}``."""
    session_dir: str | Path | None = None
    """When set, every ``Flow.run`` records one JSONL session file there."""
    on_step: Callable[[dict[str, Any]], None] | None = None
    """Callback invoked with each step record as it is written."""


def ask(
    ctx: RunContext,
    prompt: str,
    *,
    instructions: str | Sequence[str] | None = None,
    skills: Sequence[str | Path] | None = None,
    include_default_skills: bool = False,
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
    it selects the per-node config for this step and is what the session
    log's ``node`` field records. Explicit ``model``/``provider``/
    ``thinking_level`` arguments win over both config layers.

    ``skills`` / ``include_default_skills`` pass through to the Agent's
    native skill mechanism (metadata in the prompt, bodies loaded on demand
    — see :class:`pi2py.agent.Agent`).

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
    cfg = (deps.node_configs or {}).get(node_name) if deps.node_configs else None
    # Explicit ask() arguments sit above the node config, which sits above the flow defaults.
    cfg_model = model or (cfg.model if cfg else None) or deps.model
    cfg_provider = provider or (cfg.provider if cfg else None) or deps.provider
    cfg_thinking = thinking_level or (cfg.thinking_level if cfg else None) or deps.thinking_level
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
            include_default_skills=include_default_skills,
            mcp_servers=mcp_servers if mcp_servers is not None else deps.mcp_servers,
            thinking_level=cfg_thinking,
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
                    "providerId": str(cfg_provider.get("id", "default")),
                    "model": cfg_model,
                    "thinkingLevel": cfg_thinking or "default",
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


_END = object()
"""Internal edge target meaning ``[*]`` — derived from an ``End[...]`` hint."""


def _edges(node_cls: type[BaseNode[Any, Any, Any]]) -> list[Any]:
    """Edge targets of a node: node classes plus ``_END`` markers, in hint order.

    Reads ``run``'s return annotation; every union member must be a
    ``BaseNode`` subclass or ``End`` — anything else is a wiring error, not a
    silently dropped edge.
    """
    try:
        hints = get_type_hints(node_cls.run)
    except NameError as exc:
        raise ValueError(
            f"{node_cls.__name__}.run return annotation cannot be resolved: {exc}"
        ) from exc
    hint = hints.get("return")
    if hint is None:
        raise ValueError(
            f"{node_cls.__name__}.run needs a return annotation "
            "(the next node, or End[OutputT]) — edges come from it"
        )
    targets: list[Any] = []
    union = get_args(hint) if get_origin(hint) in (Union, UnionType) else ()
    for member in union or (hint,):
        origin = get_origin(member) or member
        if origin is End:
            targets.append(_END)
        elif isinstance(origin, type) and issubclass(origin, BaseNode):
            if origin is BaseNode:
                raise ValueError(
                    f"{node_cls.__name__}.run annotation includes plain BaseNode; "
                    "name a concrete next node"
                )
            targets.append(origin)
        else:
            raise ValueError(
                f"{node_cls.__name__}.run return annotation member {member!r} "
                "is neither a BaseNode subclass nor End[...]"
            )
    return targets


class Flow[StateT, OutT]:
    """A graph of pi nodes, built from node return annotations.

    ``flow.add(First, Second, ...)`` registers nodes; the **first** one is
    the entry. Edges are discovered from each node's ``run`` return hint
    (``NextNode | End[OutT]``), so a node reachable only through an
    annotation does not need to be added.

    ``render()`` returns a Mermaid ``stateDiagram-v2``; ``run()`` executes
    the flow synchronously and prints one line per node.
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
        self._edges: dict[type[BaseNode[StateT, PiDeps, Any]], list[Any]] | None = None

    def add(self, *nodes: type[BaseNode[StateT, PiDeps, Any]]) -> Self:
        """Register nodes; the first added node becomes the entry node."""
        if self._edges is not None:
            raise RuntimeError("Flow already built; create a new Flow to add nodes")
        self._nodes.extend(nodes)
        return self

    def build(self) -> Self:
        """Resolve every node's edges (idempotent) and validate the graph."""
        if self._edges is None:
            first = self._first()
            edges = {cls: _edges(cls) for cls in self._nodes}
            self._check_reachable(edges, first)
            self._edges = edges
        return self

    def _first(self) -> type[BaseNode[StateT, PiDeps, Any]]:
        if not self._nodes:
            raise ValueError("Flow has no nodes; call flow.add(...) first")
        return self._nodes[0]

    def _check_reachable(
        self,
        edges: dict[type[BaseNode[StateT, PiDeps, Any]], list[Any]],
        entry: type[BaseNode[StateT, PiDeps, Any]],
    ) -> None:
        """Refuse registered nodes no path from the entry can ever reach."""
        seen: set[type[BaseNode[Any, Any, Any]]] = set()
        queue: list[Any] = [entry]
        while queue:
            cls = queue.pop()
            if cls in seen:
                continue
            seen.add(cls)
            queue.extend(t for t in edges.get(cls, ()) if t is not _END)
        unreachable = [cls.__name__ for cls in self._nodes if cls not in seen]
        if unreachable and entry is self._first():
            raise ValueError(
                f"unreachable node(s) from entry {entry.__name__}: {', '.join(unreachable)}"
            )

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
        self.build()
        text = _mermaid(self._nodes, self._edges, title=title or self._name, direction=direction)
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
        if deps is None:
            raise TypeError("Flow.run needs deps=PiDeps(model=..., provider=...)")
        first = self._first()
        # Resuming elsewhere wires the entry directly; nodes before it stay
        # unreachable on purpose, so reachability is only enforced from the
        # registered entry.
        if entry is None:
            self.build()
        else:
            self._edges = {cls: _edges(cls) for cls in self._nodes}
            self._check_reachable(self._edges, type(entry))
        owns_process = deps.process is None
        if owns_process:
            proc = PiProcess()
            proc.start()
            deps = replace(deps, process=proc)
        owns_session = deps.session_dir is not None
        recorder: JsonlSessionRecorder | None = None
        token: Any = None
        if owns_session and _current_recorder.get() is None:
            recorder = JsonlSessionRecorder(
                deps.session_dir,
                flow_name=self._name or "flow",
                model=deps.model,
                default_thinking_level=deps.thinking_level or "default",
            )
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
            result = self._execute(
                state,
                replace(deps, on_step=_step_total),
                entry if entry is not None else first(),
                console=run_console,
                verbose=verbose,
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
                if token is not None:
                    _current_recorder.reset(token)
            if owns_process and deps.process is not None:
                deps.process.close()
        return result

    @staticmethod
    def _execute(
        state: StateT,
        deps: PiDeps,
        node: BaseNode[StateT, PiDeps, Any],
        *,
        console: Console,
        verbose: bool,
    ) -> Any:
        """Step node by node, announcing each, until a node returns ``End``."""
        ctx = RunContext(state=state, deps=deps)
        while True:
            name = type(node).__name__
            started = time.monotonic()
            status = (
                console.status(f"▸ {name}", spinner="dots")
                if verbose and console.is_terminal
                else nullcontext()
            )
            with status:
                result = node.run(ctx)
            console.print(f"[bold cyan]▸ {name}[/] [dim]{time.monotonic() - started:.1f}s[/]")
            if isinstance(result, End):
                return result.data
            if isinstance(result, BaseNode):
                node = result
            else:
                raise TypeError(
                    f"{name}.run must return a BaseNode instance or End, "
                    f"got {type(result).__name__}"
                )

    @staticmethod
    def _accumulate(total_usage: dict[str, int], step: dict[str, Any]) -> None:
        """Sum step usage into the run total (ints only, booleans excluded)."""
        for key, acc in total_usage.items():
            value = (step.get("usage") or {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_usage[key] = int(acc + value)


def _mermaid(
    nodes: list[type[BaseNode[Any, Any, Any]]],
    edges: dict[type[BaseNode[Any, Any, Any]], list[Any]],
    *,
    title: str | None,
    direction: Direction | None,
) -> str:
    """Render one ``stateDiagram-v2`` from resolved edges.

    A node with several edge targets routes through a ``decision`` choice
    pseudo-state; declarations follow ``add()`` order with each decision
    right after its source node, and edges follow the same order.
    """
    lines: list[str] = []
    if title:
        lines += ["---", f"title: {title}", "---"]
    lines.append("stateDiagram-v2")
    if direction is not None:
        lines.append(f"  direction {direction}")

    def _name(cls: type[BaseNode[Any, Any, Any]]) -> str:
        return cls.__name__

    declarations: list[tuple[str, str | None]] = []
    decision_ids: dict[type[BaseNode[Any, Any, Any]], str] = {}
    for cls in nodes:
        declarations.append((_name(cls), None))
        if len(edges.get(cls, ())) > 1:
            n = len(decision_ids) + 1
            decision_ids[cls] = "decision" if n == 1 else f"decision{n}"
            declarations.append((decision_ids[cls], "decision"))
    for node_id, kind in declarations:
        lines.append(f"  {node_id}" if kind is None else f"  state {node_id} <<choice>>")
    lines.append("")
    lines.append(f"  [*] --> {_name(nodes[0])}")
    for cls in nodes:
        if cls in decision_ids:
            lines.append(f"  {_name(cls)} --> {decision_ids[cls]}")
            source = decision_ids[cls]
        else:
            source = _name(cls)
        for target in edges.get(cls, ()):
            sink = "[*]" if target is _END else _name(target)
            lines.append(f"  {source} --> {sink}")
    return "\n".join(lines)
