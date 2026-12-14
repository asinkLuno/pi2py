"""Terminal view of a harness run, driven by the same events the web UI consumes.

Opt-in: ``h.run(verbose=True)``. Every node prints a header when it starts, its
assistant messages as they complete (reasoning dim, text as markdown, tool
calls and results on one line each), and a status line with duration and usage
when it finishes. The text of the message currently streaming is shown live.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from rich.console import Console, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Mapping

_PREVIEW = 80


def _preview(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW else text[: _PREVIEW - 1] + "…"


class HarnessPrinter:
    """Prints harness events to a rich :class:`Console`."""

    def __init__(self, harness: Any, *, console: Console | None = None) -> None:
        self.harness = harness
        self.console = console if console is not None else Console()
        self._live: Live | None = None
        self._streaming = ""
        self._previous: Any = None

    @contextmanager
    def installed(self, verbose: bool):
        """Route ``harness.on_event`` through this printer for the duration (no-op unless verbose)."""
        previous = self.harness.on_event
        if verbose:
            self._previous = previous  # an existing listener (the web UI) still sees everything
            self.harness.on_event = self.handle
        try:
            yield self
        finally:
            if verbose:
                self.harness.on_event = previous
                self._stop_live()

    def handle(self, event: Mapping[str, Any]) -> None:
        previous = self._previous
        if previous is not None:
            previous(event)
        kind = event["type"]
        if kind == "attempt_started":
            self.console.print(Text(f"▸ {event['node_id']}", style="bold cyan"))
        elif kind == "attempt_messages":
            self._messages(event)
        elif kind == "attempt_finished":
            self._finished(event)
        elif kind == "run_finished":
            self._run(event)

    def _messages(self, event: Mapping[str, Any]) -> None:
        op = event["op"]
        if op == "delta":
            self._streaming += event["delta"]
            self._refresh(event["field"])
            return
        self._stop_live()  # a whole message arrived; the streamed text is in it
        self._print_message(event["message"])

    def _print_message(self, message: Mapping[str, Any]) -> None:
        if message["role"] == "toolResult":
            style = "red" if message["isError"] else "dim"
            duration = (
                f" · {message['durationMs']} ms" if message.get("durationMs") is not None else ""
            )
            self.console.print(
                Text(
                    f"  ↳ {message['toolName']}: {_preview(message['content'])}{duration}",
                    style=style,
                )
            )
        elif message["role"] == "assistant":
            for block in message["blocks"]:
                if block["type"] == "thinking" and block["thinking"].strip():
                    self.console.print(Text(block["thinking"].rstrip(), style="dim italic"))
                elif block["type"] == "text" and block["text"].strip():
                    self.console.print(Markdown(block["text"]))
                elif block["type"] == "toolCall":
                    self.console.print(
                        Text(f"  ⚙ {block['name']}({_preview(block['arguments'])})", style="yellow")
                    )

    def _finished(self, event: Mapping[str, Any]) -> None:
        self._stop_live()
        if event["status"] == "completed":
            usage = event.get("usage") or {}
            tokens, cost = usage.get("input_tokens") or 0, usage.get("cost") or 0
            spent = f" · {tokens}→{usage.get('output_tokens') or 0} tok" if tokens else ""
            spent += f" · ${cost:.4f}" if cost else ""
            self.console.print(
                Text(f"✓ {event['node_id']} completed{spent}", style="green"),
                highlight=False,
            )
        else:
            self.console.print(
                Text(f"✗ {event['node_id']} {event['status']}: {event.get('error')}", style="red")
            )

    def _run(self, event: Mapping[str, Any]) -> None:
        if event["status"] == "completed":
            self.console.print(Text(f"run #{event['run_id']} completed", style="bold green"))
        else:
            self.console.print(
                Text(f"run #{event['run_id']} failed: {event.get('error')}", style="bold red")
            )

    def _renderable(self, field: str) -> RenderableType:
        return (
            Text(self._streaming, style="dim italic")
            if field == "thinking"
            else Markdown(self._streaming)
        )

    def _refresh(self, field: str) -> None:
        if not self.console.is_terminal:
            return
        if self._live is None:
            self._live = Live(
                None,
                console=self.console,
                refresh_per_second=10,
                vertical_overflow="visible",
                transient=True,
            )
            self._live.start()
        self._live.update(self._renderable(field))

    def _stop_live(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
        self._streaming = ""
