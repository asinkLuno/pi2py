"""Rich terminal rendering for streamed pi agent events.

This is the engine behind :meth:`pi2py.EventStream.print`: pi's output
(streamed reasoning + markdown text) rendered with rich instead of pi's own
TUI. Reasoning streams dim above the live-updating markdown and is dropped
from the final render.
"""

from typing import TYPE_CHECKING, Self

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


class RunPrinter:
    """Render a stream of :class:`~pi2py.agent.AgentEvent` to a terminal.

    Non-assistant messages and tool lifecycle events are skipped; only
    assistant reasoning and text are rendered. On a non-terminal console
    (pipe, log file) the live region is skipped and only the final message is
    printed. Use as a context manager (or call :meth:`close`) so an active
    ``Live`` region is always torn down even if the stream raises mid-flight.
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
        if event.type == "message_start" and role == "assistant":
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
