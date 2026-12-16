"""Harness end to end against a scripted sidecar: recording, failure, rerun, lineage."""

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from pi2py import McpServer, SidecarCommandError
from pi2py.harness import Harness, HarnessError, HarnessSettings, NodeContext
from pi2py.transport import ProcessHandle, Record

USAGE = {"input": 10, "output": 5, "cost": {"total": 0.25}}


class ScriptedProcess(ProcessHandle):
    """Answers ``agent.run`` from a ``payload -> content`` function and records payloads."""

    def __init__(
        self,
        reply: Any = lambda payload: "ok",
        events: list[dict[str, Any]] | None = None,
        new_messages: list[dict[str, Any]] | None = None,
    ) -> None:
        self.reply = reply
        self.events = events
        self.new_messages = new_messages
        self.requests: list[dict[str, Any]] = []

    async def request(
        self,
        command,
        payload=None,
        *,
        timeout=None,  # noqa: ASYNC109
        on_event=None,
    ) -> Record:
        assert command == "agent.run"
        self.requests.append(dict(payload or {}))
        if on_event is not None:
            for event in self.events or []:
                on_event({"kind": "agent", "event": event})
        out = self.reply(self.requests[-1])
        if isinstance(out, Exception):
            raise out
        return {
            "content": out,
            "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": out}], "usage": USAGE}
            ],
            "newMessages": self.new_messages,
        }

    async def close(self) -> None: ...


class State(BaseModel):
    topic: str = ""
    seen: int = 0


class Score(BaseModel):
    total: int


@pytest.fixture
def h(tmp_path: Path) -> Harness[State, str, str]:
    settings = HarnessSettings(
        model="prov/m",
        providers={"prov": {"apiKey": "k"}, "other": {"apiKey": "k"}},
    )
    return Harness(
        state_type=State,
        output_type=str,
        input_type=str,
        name="essay",
        store=tmp_path / "runs.db",
        settings=settings,
    )


async def test_run_records_every_node_as_an_attempt(h: Harness[State, str, None]) -> None:
    proc = ScriptedProcess(
        lambda p: (
            '{"total": 9}'
            if "JSON Schema" in (p["instructions"] or "")
            else f"draft of {p['input']}"
        )
    )
    h._process = proc
    calls: list[str] = []

    @h.step
    def collect(ctx: NodeContext[State, None]) -> str:
        calls.append(ctx.node_id)
        ctx.artifact("notes.txt", f"notes on {ctx.state.topic}", media_type="text/plain")
        return "raw notes"

    draft = h.ai("draft", "Write about {inputs} ({state.topic})", model="prov/m")
    score = h.ai("score", "Rate it", output=Score, model="prov/m")
    h.add(h.edge_from(h.start_node).to(collect), h.edge_from(collect).to(draft))
    h.add(h.edge_from(draft).to(score), h.edge_from(score).to(h.end_node))

    result = await h.run(None, state=State(topic="graphs"))

    assert result.status == "completed"
    assert result.output == Score(total=9)
    assert "mcpServers" not in proc.requests[0]  # nothing configured, nothing sent
    assert calls == ["collect"]
    attempts = result.attempts
    assert [a.node_id for a in attempts] == ["collect", "draft", "score"]
    assert [a.status for a in attempts] == ["completed"] * 3
    assert [a.model for a in attempts] == [None, "prov/m", "prov/m"]
    assert attempts[1].usage == '{"input_tokens": 10, "output_tokens": 5, "cost": 0.25}'
    assert attempts[0].state_before == '{"topic": "graphs", "seen": 0}'

    assert proc.requests[0]["input"] == "Write about raw notes (graphs)"
    assert '"title": "Score"' in proc.requests[1]["instructions"]
    assert h.store.get_run(result.run_id).status == "completed"
    names = sorted(a.name for a in h.artifacts(result.run_id))
    assert names == ["messages", "messages", "notes.txt", "response", "response"]
    notes = next(a for a in h.artifacts(result.run_id) if a.name == "notes.txt")
    assert h.read(notes) == b"notes on graphs"
    assert h.runs()[0].id == result.run_id


async def test_failed_node_is_retried_in_place_without_rerunning_upstream(
    h: Harness[State, str, None],
) -> None:
    fail_once = {"n": 0}

    def reply(payload: dict[str, Any]) -> str:
        fail_once["n"] += 1
        if fail_once["n"] == 1:
            raise SidecarCommandError("provider returned status 503: busy")
        return "done"

    h._process = ScriptedProcess(reply)
    upstream_calls: list[int] = []

    @h.step
    def collect(ctx: NodeContext[State, None]) -> str:
        upstream_calls.append(1)
        return "in"

    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(collect), h.edge_from(collect).to(work))
    h.add(h.edge_from(work).to(h.end_node))

    with pytest.raises(SidecarCommandError, match="503"):
        await h.run(None)
    first_run = h.runs()[0]
    assert first_run.status == "failed"
    assert "AgentError: provider returned status 503" in (first_run.error or "")

    result = await h.rerun(first_run.id)
    assert result.run_id == first_run.id
    assert result.output == "done"
    assert upstream_calls == [1]
    assert h.store.get_run(first_run.id).status == "completed"
    failed, retried = h.attempts(first_run.id)[1], h.attempts(first_run.id)[2]
    assert (failed.node_id, failed.status, failed.seq) == ("work", "error", 2)
    assert (retried.node_id, retried.status, retried.seq) == ("work", "completed", 3)
    assert retried.parent_attempt_id == failed.id
    # a retry is a real execution, so lineage keeps it; only copies are resolved
    assert [a.id for a in h.lineage(first_run.id)] == [a.id for a in h.attempts(first_run.id)]


async def test_rerun_from_node_creates_child_run_with_copied_upstream(
    h: Harness[State, str, None],
) -> None:
    proc = ScriptedProcess(lambda p: f"[{p['model']}] {p['input']}")
    h._process = proc
    upstream_calls: list[int] = []

    @h.step
    def collect(ctx: NodeContext[State, None]) -> str:
        upstream_calls.append(1)
        return "in"

    a = h.ai("a", "A {inputs}")
    b = h.ai("b", "B {inputs}")
    h.add(h.edge_from(h.start_node).to(collect), h.edge_from(collect).to(a))
    h.add(h.edge_from(a).to(b), h.edge_from(b).to(h.end_node))
    first = await h.run(None, state=State(topic="t"))

    result = await h.rerun(
        first.run_id,
        from_node="a",
        patch_inputs="patched",
        patch_state={"topic": "new"},
        set_model={"a": "other/model"},
    )

    assert result.output == "[m] B [model] A patched"
    assert upstream_calls == [1]
    child = h.store.get_run(result.run_id)
    assert child.parent_run_id == first.run_id
    assert child.from_node == "a"
    assert [r.id for r in h.runs()] == [first.run_id, result.run_id]
    copied, a2, b2 = h.attempts(result.run_id)
    assert copied.status == "copied"
    assert copied.output == '"in"'
    assert (a2.status, a2.model, a2.inputs) == ("completed", "other/model", '"patched"')
    assert a2.state_before == '{"topic": "new", "seen": 0}'
    # lineage resolves the copy to the original attempt
    assert [a.id for a in h.lineage(result.run_id)] == [
        h.attempts(first.run_id)[0].id,
        a2.id,
        b2.id,
    ]


async def test_rerun_rejects_bad_targets(h: Harness[State, str, None]) -> None:
    h._process = ScriptedProcess()
    h.add(h.edge_from(h.start_node).to(h.end_node))
    run = await h.run(None)
    with pytest.raises(HarnessError, match="no failed attempt"):
        await h.rerun(run.run_id)
    with pytest.raises(HarnessError, match="no attempt for node 'zzz'"):
        await h.rerun(run.run_id, from_node="zzz")
    with pytest.raises(HarnessError, match="unknown node"):
        h.node("nope")


async def test_ai_node_without_any_model_is_a_clear_error(tmp_path: Path) -> None:
    h = Harness(state_type=State, output_type=str, store=tmp_path / "runs.db")
    h._process = ScriptedProcess()
    work = h.ai("work", "do")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    with pytest.raises(HarnessError, match=r"node 'work' needs a model"):
        await h.run(None)


def test_settings_resolve_model_from_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pi2py.toml").write_text(
        '[nodes.work]\nmodel = "cfg/model"\n[providers.dianxian-note]\napi = "openai-completions"\n'
        'base_url = "https://x"\napi_key = "${DIANXIAN_API_KEY}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("DIANXIAN_API_KEY", "secret")
    monkeypatch.setenv("PI2PY_DB_PATH", str(tmp_path / "env.db"))
    settings = HarnessSettings(db_path=Path("arg.db"))
    assert settings.db_path == Path("arg.db")  # explicit argument beats the environment
    assert HarnessSettings().db_path == Path(str(tmp_path / "env.db"))  # env beats toml
    assert settings.node("work").model == "cfg/model"
    assert settings.providers["dianxian-note"].api_key == "secret"
    assert HarnessSettings().providers["dianxian-note"].payload()["apiKey"] == "secret"


async def test_events_report_every_attempt_and_the_run(h: Harness[State, str, str]) -> None:
    h._process = ScriptedProcess()
    events: list[dict[str, Any]] = []
    h.on_event = events.append
    work = h.ai("work", "do {inputs}")

    fail = {"yes": True}

    @h.step
    def boom(ctx: NodeContext[State, None]) -> str:
        if fail["yes"]:
            raise ValueError("nope")
        return "fine"

    h.add(h.edge_from(h.start_node).to(boom), h.edge_from(boom).to(work))
    h.add(h.edge_from(work).to(h.end_node))
    with pytest.raises(ValueError, match="nope"):
        await h.run(None)
    fail["yes"] = False
    await h.run(None)

    kinds = [(e["type"], e.get("node_id"), e.get("status")) for e in events]
    assert kinds == [
        ("attempt_started", "boom", None),
        ("attempt_finished", "boom", "error"),
        ("run_finished", None, "failed"),
        ("attempt_started", "boom", None),
        ("attempt_finished", "boom", "completed"),
        ("attempt_started", "work", None),
        ("attempt_finished", "work", "completed"),
        ("run_finished", None, "completed"),
    ]
    assert (events[0]["run_id"], events[0]["seq"]) == (1, 1)
    assert events[0]["attempt_id"]
    assert events[1]["error"] == "ValueError: nope"
    assert events[-1]["output"] == "ok"


async def test_serve_exposes_graph_runs_attempts_and_events(
    h: Harness[State, str, str], tmp_path: Path
) -> None:
    import json
    import urllib.request

    h._process = ScriptedProcess(lambda p: f"done {p['input']}")
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    await h.run("x")

    with h.serve() as (url, events):
        assert url.startswith("http://127.0.0.1:")

        def get(path: str) -> Any:
            with urllib.request.urlopen(url + path, timeout=5) as resp:
                return json.load(resp)

        assert get("/api/graph") == {"name": "essay", "mermaid": h.render(), "nodes": ["work"]}
        assert [r["id"] for r in get("/api/runs")] == [1]
        attempts = get("/api/runs/1/attempts")
        assert [(a["node_id"], a["status"], a["output"]) for a in attempts] == [
            ("work", "completed", '"done do x"')
        ]
        with pytest.raises(Exception, match="404"):  # urllib raises HTTPError itself
            get("/api/runs/9/attempts")

        await h.run("y")
        live = [events.get(timeout=5) for _ in range(3)]
        assert [(e["type"], e.get("node_id")) for e in live] == [
            ("attempt_started", "work"),
            ("attempt_finished", "work"),
            ("run_finished", None),
        ]

        page = urllib.request.urlopen(url + "/", timeout=5).read()  # noqa: ASYNC210
        assert b'<div id="root">' in page


def _streamed_events() -> list[dict[str, Any]]:
    """What the sidecar sends for one assistant turn with a thought and one tool call."""
    assistant = {
        "role": "assistant",
        "model": "prov/m",
        "content": [
            {"type": "thinking", "thinking": "hm", "thinkingSignature": "secret"},
            {"type": "text", "text": "look"},
            {"type": "toolCall", "id": "c1", "name": "read", "arguments": {"path": "a.txt"}},
        ],
    }
    return [
        {"type": "message_start", "message": {**assistant, "content": []}},
        {
            "type": "message_update",
            "message": {**assistant, "content": [{"type": "thinking", "thinking": "h"}]},
            "assistantMessageEvent": {"type": "thinking_delta", "delta": "hm"},
        },
        {
            "type": "message_update",
            "message": {**assistant, "content": [{"type": "text", "text": "l"}]},
            "assistantMessageEvent": {"type": "text_delta", "delta": "ook"},
        },
        {"type": "message_end", "message": assistant},
        {
            "type": "tool_execution_start",
            "toolCallId": "c1",
            "toolName": "read",
            "args": {"path": "a.txt"},
        },
        {
            "type": "tool_execution_end",
            "toolCallId": "c1",
            "toolName": "read",
            "result": {"content": [{"type": "text", "text": "data"}]},
            "isError": False,
            "durationMs": 12,
        },
        {
            "type": "message_end",
            "message": {
                "role": "toolResult",
                "toolCallId": "c1",
                "toolName": "read",
                "content": [{"type": "text", "text": "data"}],
                "isError": False,
                "durationMs": 12,
            },
        },
    ]


async def test_ai_node_streams_tidy_messages_and_stores_them(h: Harness[State, str, str]) -> None:
    events: list[dict[str, Any]] = []
    h.on_event = events.append
    h._process = ScriptedProcess(lambda p: f"done {p['input']}", events=_streamed_events())
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    result = await h.run("x")

    attempt = h.attempts(result.run_id)[0]
    assert h.messages(attempt.id) == [
        {
            "role": "assistant",
            "model": "prov/m",
            "blocks": [
                {"type": "thinking", "thinking": "hm"},
                {"type": "text", "text": "look"},
                {"type": "toolCall", "id": "c1", "name": "read", "arguments": {"path": "a.txt"}},
            ],
        },
        {
            "role": "toolResult",
            "toolCallId": "c1",
            "toolName": "read",
            "content": "data",
            "isError": False,
            "durationMs": 12,
        },
    ]
    patches = [
        {k: v for k, v in e.items() if k in ("op", "index", "field", "delta")}
        for e in events
        if e["type"] == "attempt_messages"
    ]
    assert patches == [
        {"op": "set", "index": 0},
        {"op": "delta", "index": 0, "field": "thinking", "delta": "hm"},
        {"op": "delta", "index": 0, "field": "text", "delta": "ook"},
        {"op": "set", "index": 0},
        {"op": "set", "index": 1},
    ]
    assert "secret" not in json.dumps(h.messages(attempt.id))
    assert h.messages(h.attempts(result.run_id)[0].id)[1]["content"] == "data"


async def test_function_node_has_no_messages(h: Harness[State, str, str]) -> None:
    work = h.step(lambda ctx: f"done {ctx.inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    assert h.messages((await h.run("x")).attempts[0].id) == []


async def test_messages_endpoint(h: Harness[State, str, str]) -> None:
    h._process = ScriptedProcess(lambda p: f"done {p['input']}", events=_streamed_events())
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    result = await h.run("x")
    with h.serve() as (url, _events):
        with urllib.request.urlopen(  # noqa: ASYNC210
            f"{url}/api/attempts/{result.attempts[0].id}/messages", timeout=5
        ) as resp:
            body = json.load(resp)
        assert [m["role"] for m in body] == ["assistant", "toolResult"]
        with pytest.raises(Exception, match="404"):
            urllib.request.urlopen(f"{url}/api/attempts/99/messages", timeout=5)  # noqa: ASYNC210


async def test_verbose_run_prints_each_node(h: Harness[State, str, str]) -> None:
    from rich.console import Console

    from pi2py.harness.print import HarnessPrinter

    console = Console(record=True, width=120, force_terminal=False)
    h._process = ScriptedProcess(lambda p: f"done {p['input']}", events=_streamed_events())
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    with HarnessPrinter(h, console=console).installed(True):
        result = await h.run("x")
    text = console.export_text()
    assert "▸ work" in text
    assert "hm" in text
    assert "look" in text
    assert "⚙ read(" in text
    assert "↳ read: data · 12 ms" in text
    assert "✓ work completed" in text
    assert f"run #{result.run_id} completed" in text
    assert h.on_event is None  # the chain is undone afterwards


async def test_mcp_servers_reach_the_agent_and_a_node_replaces_them(tmp_path: Path) -> None:
    shared = McpServer(url="https://mcp.example/mcp")
    browser = McpServer(command="npx", args=["-y", "chrome-devtools-mcp"], tool_prefix="browser")
    settings = HarnessSettings(
        model="prov/m",
        providers={"prov": {"apiKey": "k"}},
        mcp_servers=[shared],
        nodes={"browse": {"mcp_servers": [browser]}},
    )
    h = Harness(
        state_type=State,
        output_type=str,
        input_type=str,
        name="tools",
        store=tmp_path / "runs.db",
        settings=settings,
    )
    proc = ScriptedProcess(lambda p: "ok")
    h._process = proc
    plain, browse = h.ai("plain", "do"), h.ai("browse", "do")
    h.add(h.edge_from(h.start_node).to(plain), h.edge_from(plain).to(browse))
    h.add(h.edge_from(browse).to(h.end_node))

    assert (await h.run("x")).status == "completed"

    default, own = (r["mcpServers"] for r in proc.requests)
    assert default == [shared.payload()]
    assert own == [browser.payload()]


def test_mcp_servers_load_from_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pi2py.toml").write_text(
        '[[mcp_servers]]\nurl = "https://mcp.example/mcp"\ntool_prefix = "docs"\n', encoding="utf-8"
    )
    assert HarnessSettings().mcp_servers == [
        McpServer(url="https://mcp.example/mcp", tool_prefix="docs")
    ]


async def test_session_asks_share_one_conversation(h: Harness[State, str, None]) -> None:
    proc = ScriptedProcess(lambda p: f"done {p['input']}")
    h._process = proc

    @h.step
    async def talk(ctx: NodeContext[State, None]) -> str:
        await ctx.ask("first", session=True)
        return (await ctx.ask("second", session=True)).content

    @h.step
    async def plain(ctx: NodeContext[State, None]) -> str:
        await ctx.ask("first")
        return (await ctx.ask("second")).content

    h.add(h.edge_from(h.start_node).to(talk), h.edge_from(talk).to(plain))
    h.add(h.edge_from(plain).to(h.end_node))

    assert (await h.run(None)).output == "done second"
    shared_first, shared_second, plain_first, plain_second = proc.requests
    assert shared_second["messages"][: len(shared_first["messages"])] == shared_first["messages"]
    assert plain_second["messages"] == plain_first["messages"]
