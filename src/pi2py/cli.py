"""``pi2py`` CLI: run / sessions / inspect.

``run`` executes a ``module:flow`` entry (a ``Flow`` object, a module-level
``main`` function or a script path); ``sessions`` lists recorded JSONL
sessions; ``inspect`` renders one session's aggregates and step tree. All
three are offline-capable: only ``run`` touches a sidecar.
"""

from __future__ import annotations

import argparse
import importlib
import runpy
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from pi2py.config import load_flow_config
from pi2py.render_flow import FlowRunSummary
from pi2py.session import SessionDetail, list_sessions, parse_session

__all__ = ("main",)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi2py", description="pi2py flow runner and session inspector"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a flow (module:Flow or script path)")
    run.add_argument("target", help="module:Flow or a python script path")
    run.add_argument("--config", default="pi2py.toml", help="pi2py.toml path")
    run.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="Node.field=value",
        help="runtime override (repeatable)",
    )
    run.add_argument("--session-dir", default=None, help="override session_dir")
    run.add_argument("--quiet", action="store_true", help="suppress step output")

    sessions = sub.add_parser("sessions", help="list recorded sessions")
    sessions.add_argument("--dir", default="logs/sessions")
    sessions.add_argument("--limit", type=int, default=20)

    inspect = sub.add_parser("inspect", help="inspect one session")
    inspect.add_argument("session", help="session id or .jsonl path")
    inspect.add_argument("--dir", default="logs/sessions")
    inspect.add_argument("--full", action="store_true", help="show every step")
    inspect.add_argument("--step", type=int, default=None, metavar="N")
    inspect.add_argument("--json", action="store_true", help="raw JSON output")
    return parser


def _load_flow(target: str) -> object:
    """Import ``module:Attr`` or exec a script path and return the flow."""
    if ":" in target and not Path(target).exists():
        module_name, _, attr = target.partition(":")
        module = importlib.import_module(module_name)
        return getattr(module, attr)
    namespace = runpy.run_path(target)
    if "flow" in namespace:
        return namespace["flow"]
    if "main" in namespace:
        return namespace["main"]
    raise SystemExit(f"{target}: no `flow` object or `main` function found")


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_flow_config(Path(args.config)) if Path(args.config).exists() else None
    target = _load_flow(args.target)

    if callable(target) and not hasattr(target, "run"):
        target()  # module-level main(): the script owns its own deps
        return 0
    flow = target
    deps = getattr(flow, "_last_deps", None)
    if deps is None:
        from pi2py.flow import PiDeps

        provider = getattr(flow, "provider", None) or {}
        deps = PiDeps(
            model=getattr(flow, "model", ""),
            provider=provider,
            runtime_overrides=tuple(args.sets),
            session_dir=args.session_dir or (cfg.session_dir if cfg else None),
            node_configs=cfg.nodes if cfg else None,
            providers=cfg.providers if cfg else None,
        )
    from pi2py.flow import Flow

    if not isinstance(flow, Flow):
        raise SystemExit(f"{args.target}: {type(flow).__name__} is not a Flow")
    state = getattr(flow, "_state_factory", lambda: object())()
    flow.run(state, deps=deps, verbose=not args.quiet)
    return 0


def cmd_sessions(args: argparse.Namespace) -> int:
    console = Console()
    table = Table(title="pi2py sessions")
    for column in (
        "session", "flow", "status", "r/s", "total", "tokens", "slowest", "when"
    ):
        table.add_column(column)
    for s in list_sessions(args.dir, limit=args.limit):
        detail = parse_session(s.path)
        table.add_row(
            s.id,
            s.flow_name,
            "[green]ok[/]" if s.status == "ok" else "[red]" + s.status + "[/]",
            f"{s.rounds}/{s.step_count}",
            f"{s.total_elapsed_ms / 1000:.2f}s",
            str(s.total_tokens),
            detail.slowest_node or "-",
            s.path.name,
        )
    console.print(table)
    return 0


def _resolve_session(ref: str, directory: str) -> Path:
    path = Path(ref)
    if path.exists():
        return path
    candidate = Path(directory) / f"{ref}.jsonl"
    if candidate.exists():
        return candidate
    raise SystemExit(f"session not found: {ref}")


def _step_tree(detail: SessionDetail) -> Tree:
    tree = Tree("steps")
    for step in detail.steps:
        mark = "✓" if step.get("status") == "ok" else "✗"
        config = step.get("effectiveConfig") or {}
        label = (
            f"{mark} {step.get('node')} (r{step.get('round', 0)})"
            f" [{config.get('model', '?')} · {config.get('thinkingLevel', '-')}]"
            f" {int(step.get('elapsedMs', 0) or 0)}ms"
            f" {step.get('transition', '')}".rstrip()
        )
        tree.add(label)
    return tree


def cmd_inspect(args: argparse.Namespace) -> int:
    console = Console()
    path = _resolve_session(args.session, args.dir)
    detail = parse_session(path)
    if args.json:
        import json

        for record in detail.steps:
            print(json.dumps(record, ensure_ascii=False))
        if detail.end is not None:
            print(json.dumps(detail.end, ensure_ascii=False))
        return 0

    end = detail.end or {}
    total = detail.total_usage
    console.print(
        Panel(
            f"{detail.header.get('flowName', '?')} · {detail.header.get('task', '')}\n"
            f"{end.get('totalElapsedMs', detail.total_elapsed_ms) / 1000:.2f}s ·"
            f" {total.get('total', 0)} tok ({total.get('input', 0)}→"
            f"{total.get('output', 0)}) · {len(detail.steps)} steps ·"
            f" {end.get('rounds', 0)} rounds\n"
            f"slowest: {detail.slowest_node or '-'} ·"
            f" token-heaviest: {detail.token_heaviest_node or '-'} ·"
            f" status: {end.get('status', 'running')}\n"
            f"overrides: {detail.header.get('runtimeOverrides', []) or 'none'}",
            title=path.name,
        )
    )
    console.print(FlowRunSummary(detail).render())
    console.print(_step_tree(detail))

    steps = detail.steps
    if args.step is not None:
        steps = [s for s in steps if s.get("seq") == args.step]
    elif not args.full:
        steps = []
    for step in steps:
        body = Table.grid(padding=(0, 1))
        body.add_column(style="bold")
        body.add_column()
        for key in ("instructions", "prompt", "output", "error"):
            value = step.get(key)
            if value:
                body.add_row(key, str(value))
        console.print(
            Panel(
                body,
                title=f"{step.get('node')} #{step.get('seq')}",
                expand=False,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {
        "run": cmd_run,
        "sessions": cmd_sessions,
        "inspect": cmd_inspect,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
