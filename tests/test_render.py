"""RunPrinter + AgentEvent tests — pure, no sidecar, no network."""

import io

from rich.console import Console
lazy import pytest

from pi2py.agent import AgentEvent, RunPrinter


def make_console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    # force_terminal=False: the assertions below assume the non-live render
    # path, and ambient FORCE_COLOR (e.g. CI sandboxes) would otherwise flip
    # the console into terminal mode.
    return Console(file=buf, width=80, force_terminal=False), buf


def run_event(raw: dict) -> AgentEvent:
    return AgentEvent(type=str(raw.get("type", "")), raw=raw)


def assistant_stream(
    thinking: str = "let me think", text: str = "# Title\n\nhello world"
) -> list[AgentEvent]:
    """A realistic event sequence for one assistant message."""
    return [
        run_event({"type": "agent_start"}),
        run_event({"type": "message_start", "message": {"role": "user", "content": []}}),
        run_event({"type": "message_end", "message": {"role": "user", "content": []}}),
        run_event({"type": "message_start", "message": {"role": "assistant", "content": []}}),
        run_event({"type": "turn_start"}),
        run_event(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "thinking_delta", "delta": thinking},
            }
        ),
        run_event(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_delta", "delta": text},
            }
        ),
        run_event(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                },
            }
        ),
        run_event({"type": "turn_end", "message": {"role": "assistant"}, "toolResults": []}),
        run_event({"type": "agent_end", "messages": []}),
    ]


def feed(printer: RunPrinter, events: list[AgentEvent]) -> None:
    for event in events:
        printer.handle(event)


def test_final_render_is_markdown_not_source() -> None:
    console, buf = make_console()
    feed(RunPrinter(console=console), assistant_stream())
    out = buf.getvalue()
    assert "hello world" in out
    assert "Title" in out
    assert "# Title" not in out  # rendered as a heading, not raw markdown


def test_markdown_off_prints_plain_text() -> None:
    console, buf = make_console()
    feed(RunPrinter(console=console, markdown=False), assistant_stream())
    assert "# Title" in buf.getvalue()


def test_thinking_is_transient() -> None:
    console, buf = make_console()
    feed(RunPrinter(console=console), assistant_stream(thinking="secret reasoning"))
    assert "secret reasoning" not in buf.getvalue()


def test_thinking_only_message_still_prints() -> None:
    console, buf = make_console()
    feed(RunPrinter(console=console), assistant_stream(text=""))
    assert "let me think" in buf.getvalue()


def test_live_path_on_forced_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    buf = io.StringIO()
    console = Console(file=buf, width=80, force_terminal=True)
    feed(RunPrinter(console=console), assistant_stream())
    out = buf.getvalue()
    assert "hello world" in out
    assert "let me think" in out  # visible in live frames while streaming


def test_tool_lines_print() -> None:
    console, buf = make_console()
    printer = RunPrinter(console=console)
    feed(
        printer,
        [
            run_event({"type": "tool_execution_start", "toolName": "slow_tool", "args": {"n": 8}}),
            run_event(
                {
                    "type": "tool_execution_end",
                    "toolName": "slow_tool",
                    "result": "ok",
                    "isError": False,
                    "durationMs": 8000,
                }
            ),
            run_event(
                {
                    "type": "tool_execution_end",
                    "toolName": "boom",
                    "result": "kaputt",
                    "isError": True,
                    "durationMs": 12,
                }
            ),
        ],
    )
    out = buf.getvalue()
    assert "slow_tool" in out
    assert '"n": 8' in out
    assert "✓ slow_tool · 8.0s" in out
    assert "✗ boom" in out
    assert "kaputt" in out


def test_tool_args_truncated() -> None:
    console, buf = make_console()
    printer = RunPrinter(console=console)
    printer.handle(run_event({"type": "tool_execution_start", "toolName": "t", "args": "x" * 500}))
    out = buf.getvalue()
    assert out.count("x") == 118
    assert "…" in out


def test_run_event_accessors() -> None:
    text_update = run_event(
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "text_delta", "delta": "hi"},
        }
    )
    assert text_update.delta == "hi"
    assert text_update.thinking_delta == ""
    thinking_update = run_event(
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "thinking_delta", "delta": "hm"},
        }
    )
    assert thinking_update.delta == ""
    assert thinking_update.thinking_delta == "hm"
    ended = run_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "thinking", "thinking": "b"},
                ],
            },
        }
    )
    assert ended.content == "a"
    assert run_event({"type": "agent_end"}).message is None


def test_print_error_stops_live_and_escapes_markup() -> None:
    console, buf = make_console()
    printer = RunPrinter(console=console)
    printer.print_error(RuntimeError("bad [red]bracket[/red]"))
    out = buf.getvalue()
    assert "✗ RuntimeError: bad [red]bracket[/red]" in out
