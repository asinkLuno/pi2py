"""Rich flow rendering: live step lines and a run summary.

:func:`flow_summary_line` and :class:`FlowRunSummary` are driven from the
step records :func:`pi2py.flow.Flow.run` emits through ``on_step`` — the
renderer never touches the graph, so it works offline from a parsed session
just as well as live.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pi2py.session import SessionDetail

__all__ = ("FlowRunSummary", "print_flow_summary", "summary_line")

_MARK = {"ok": "[green]✓[/]", "error": "[red]✗[/]"}


def summary_line(step: Mapping[str, object]) -> Text:
    """One persistent line per finished step, e.g.

    ``✓ Plan (r1) [dots3-note-prev · high] 0.41s 244 tok (64→180) → Code``
    """
    raw_config = step.get("effectiveConfig")
    config: dict[str, object] = raw_config if isinstance(raw_config, dict) else {}
    raw_usage = step.get("usage")
    usage: dict[str, object] = raw_usage if isinstance(raw_usage, dict) else {}
    mark = _MARK.get(str(step.get("status", "ok")), "[red]✗[/]")
    model = config.get("model") or "?"
    level = config.get("thinkingLevel") or "default"
    transition = str(step.get("transition") or "")
    text = Text()
    text.append(f"{mark} {step.get('node')} ")
    text.append(f"(r{step.get('round', 0)}) ", style="dim")
    text.append(f"[{model} · {level}] ", style="cyan")
    elapsed = step.get("elapsedMs")
    seconds = (int(elapsed) if isinstance(elapsed, (int, float)) else 0) / 1000
    text.append(f"{seconds:.2f}s ")
    text.append(
        f"{usage.get('total', 0)} tok ({usage.get('input', 0)}→{usage.get('output', 0)}) ",
        style="dim",
    )
    if str(step.get("status")) == "error":
        text.append("ERROR ", style="bold red")
    text.append(transition, style="magenta" if "REJECTED" in transition else "green")
    return text


class FlowRunSummary:
    """End-of-run compact table: totals plus per-node share bars."""

    def __init__(self, detail: SessionDetail) -> None:
        self._detail = detail

    def render(self) -> Group:
        end = self._detail.end or {}
        header = Table.grid(padding=(0, 2))
        header.add_column(style="bold")
        header.add_column()
        header.add_row(
            "total",
            f"{(end.get('totalElapsedMs') or self._detail.total_elapsed_ms) / 1000:.2f}s"
            f" · {self._detail.total_usage.get('total', 0)} tok"
            f" ({self._detail.total_usage.get('input', 0)}→"
            f"{self._detail.total_usage.get('output', 0)})"
            f" · {end.get('stepCount', len(self._detail.steps))} steps"
            f" · {end.get('rounds', 0)} rounds",
        )
        if self._detail.slowest_node:
            header.add_row("slowest", self._detail.slowest_node)
        if self._detail.token_heaviest_node:
            header.add_row("token-heaviest", self._detail.token_heaviest_node)
        table = Table(box=None, pad_edge=False)
        table.add_column("node")
        table.add_column("calls", justify="right")
        table.add_column("model")
        table.add_column("level")
        table.add_column("elapsed", justify="right")
        table.add_column("share")
        table.add_column("tokens", justify="right")
        table.add_column("share")
        for stats in sorted(
            self._detail.node_stats.values(),
            key=lambda s: s.total_elapsed_ms,
            reverse=True,
        ):
            table.add_row(
                stats.node,
                str(stats.calls),
                ",".join(stats.models_used) or "-",
                ",".join(stats.thinking_levels) or "-",
                f"{stats.total_elapsed_ms / 1000:.2f}s",
                self._detail.share_bars(stats, "total_elapsed_ms"),
                str(stats.total_tokens),
                self._detail.share_bars(stats, "total_tokens"),
            )
        return Group(header, table)


def print_flow_summary(detail: SessionDetail, console: Console) -> None:
    """Print the compact end-of-run summary table."""
    console.print(FlowRunSummary(detail).render())
