"""Rich terminal rendering for streamed pi agent events.

This is the engine behind :meth:`pi2py.EventStream.print`: pi's output
(streamed reasoning + markdown text + tool-call lines) rendered with rich
instead of pi's own TUI. Reasoning streams dim above the live-updating markdown
and is dropped from the final render; tool calls print start/end lines so
long-running tools stay visible.
"""

import json
from typing import TYPE_CHECKING, Self
lazy from collections.abc import Mapping

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

if TYPE_CHECKING:
    from pi2py.agent import AgentEvent


class LiveRegion:
    """A transient rich `Live` region following a streaming renderable.

    Nothing is shown on a non-terminal console, and whatever was shown
    vanishes on :meth:`stop` — the caller prints the finished message.
    """

    def __init__(self, console: Console) -> None:
        self._console = console
        self._live: Live | None = None

    def update(self, renderable: RenderableType) -> None:
        """Show `renderable`, replacing whatever the region showed before."""
        if not self._console.is_terminal:
            return
        if self._live is None:
            # transient: lines that already scrolled off-screen cannot be
            # erased and remain in the scrollback — the final render is clean
            self._live = Live(
                renderable,
                console=self._console,
                refresh_per_second=10,
                vertical_overflow="visible",
                transient=True,
            )
            self._live.start()
        else:
            self._live.update(renderable)

    def stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None


def _preview(value: object, limit: int = 120) -> str:
    """One-line, bounded preview of a tool call's args or result."""
    try:
        text = json.dumps(value, ensure_ascii=False)
    except TypeError, ValueError:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class RunPrinter:
    """Render a stream of :class:`~pi2py.agent.AgentEvent` to a terminal.

    Assistant reasoning and text stream in a live-updating markdown region;
    tool calls print a line when they start and a line with duration when they
    finish, so long-running tools stay visible. On a non-terminal console
    (pipe, log file) the live region is skipped; tool lines and the final
    message still print. Use as a context manager (or call :meth:`close`) so
    an active ``Live`` region is always torn down even if the stream raises
    mid-flight.
    """

    def __init__(self, *, console: Console | None = None, markdown: bool = True) -> None:
        self._console = console if console is not None else Console()
        self._markdown = markdown
        self._region = LiveRegion(self._console)
        self._thinking = ""
        self._text = ""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop any active Rich Live region without printing an incomplete turn."""
        self._region.stop()
        self._thinking, self._text = "", ""

    def handle(self, event: AgentEvent) -> None:
        role = (event.message or {}).get("role")
        if event.type == "tool_execution_start":
            self._tool_start(event.raw)
        elif event.type == "tool_execution_end":
            self._tool_end(event.raw)
        elif event.type == "message_start" and role == "assistant":
            self._thinking, self._text = "", ""
        elif event.type == "message_update":
            if event.thinking_delta:
                self._thinking += event.thinking_delta
                self._refresh()
            if event.delta:
                self._text += event.delta
                self._refresh()
        elif event.type == "message_end" and role == "assistant":
            self._finish()

    def print_error(self, error: BaseException) -> None:
        """Stop any active live region and print a concise red error line."""
        self.close()
        self._console.print(Text(f"✗ {type(error).__name__}: {error}", style="bold red"))

    def _tool_start(self, raw: Mapping[str, object]) -> None:
        self._region.stop()
        args = _preview(raw.get("args"))
        line = f"▸ {raw.get('toolName') or '?'} {args}".rstrip()
        self._console.print(Text(line, style="dim"))

    def _tool_end(self, raw: Mapping[str, object]) -> None:
        self._region.stop()
        name = raw.get("toolName") or "?"
        seconds = raw.get("durationMs")
        took = f"{seconds / 1000:.1f}s" if isinstance(seconds, (int, float)) else "done"
        if raw.get("isError"):
            self._console.print(
                Text(f"✗ {name} · {took} · {_preview(raw.get('result'))}", style="red")
            )
        else:
            self._console.print(Text(f"✓ {name} · {took}", style="dim"))

    def _renderable(self) -> RenderableType:
        parts: list[RenderableType] = []
        if self._thinking:
            parts.append(Text(self._thinking, style="dim italic"))
        if self._text:
            parts.append(self._styled_text())
        return parts[0] if len(parts) == 1 else Group(*parts)

    def _styled_text(self) -> RenderableType:
        return Markdown(self._text) if self._markdown else Text(self._text)

    def _refresh(self) -> None:
        self._region.update(self._renderable())

    def _finish(self) -> None:
        self._region.stop()
        if self._text.strip():
            self._console.print(self._styled_text())
        elif self._thinking.strip():
            self._console.print(Text(self._thinking, style="dim"))
        self._thinking, self._text = "", ""
