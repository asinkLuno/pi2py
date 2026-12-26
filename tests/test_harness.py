"""Harness end to end against a scripted sidecar: attempts, failure, events."""

import json
from typing import TYPE_CHECKING, Any
lazy from pathlib import Path

import pytest

if TYPE_CHECKING:
    from pi2py.tools import Toolset
from pydantic import BaseModel

from pi2py import McpServer, SidecarCommandError
from pi2py.harness import (
    Harness,
    HarnessError,
    HarnessSettings,
    NodeContext,
    NodeKey,
    NodeSettings,
)
from pi2py.harness.messages import MessageLog
from pi2py.transport import ProcessHandle, Record

USAGE = {"input": 10, "output": 5, "cost": {"total": 0.25}}


class ScriptedProcess(ProcessHandle):
    """Answers ``agent.run`` from a ``payload -> content`` function and records payloads."""

    def bind_tools(self, scope: str, tools: Toolset) -> None:
        pass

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
def h() -> Harness[State, str, str]:
    settings = HarnessSettings(
        model="prov/m",
        providers={
            "prov": {"apiKey": "k", "baseUrl": "https://x.example"},
            "other": {"apiKey": "k", "baseUrl": "https://x.example"},
        },
    )
    return Harness(
        state_type=State,
        output_type=str,
        input_type=str,
        name="essay",
        settings=settings,
    )


async def test_run_records_every_node_as_an_attempt(
    h: Harness[State, str, None], capsys: pytest.CaptureFixture[str]
) -> None:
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
        return "raw notes"

    draft = h.ai("draft", "Write about {inputs} ({state.topic})", model="prov/m")
    score = h.ai("score", "Rate it", output=Score, model="prov/m")
    h.add(h.edge_from(h.start_node).to(collect), h.edge_from(collect).to(draft))
    h.add(h.edge_from(draft).to(score), h.edge_from(score).to(h.end_node))

    result = await h.run(None, state=State(topic="graphs"))

    assert capsys.readouterr().out == ""  # quiet unless verbose
    assert result.output == Score(total=9)
    assert "mcpServers" not in proc.requests[0]  # nothing configured, nothing sent
    assert calls == ["collect"]
    attempts = result.attempts
    assert [a.node_id for a in attempts] == ["collect", "draft", "score"]
    assert [a.status for a in attempts] == ["completed"] * 3
    assert [a.model for a in attempts] == [None, "prov/m", "prov/m"]
    usage = attempts[1].usage
    assert usage is not None
    assert (usage["input_tokens"], usage["output_tokens"], usage["cost"]) == (10, 5, 0.25)

    assert proc.requests[0]["input"] == "Write about raw notes (graphs)"
    assert '"title": "Score"' in proc.requests[1]["instructions"]
    assert h.runs() == [result]


async def test_failed_ai_node_fails_the_run_with_its_error(h: Harness[State, str, None]) -> None:
    def reply(payload: dict[str, Any]) -> str:
        raise SidecarCommandError("provider returned status 503: busy")

    h._process = ScriptedProcess(reply)
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))

    with pytest.raises(SidecarCommandError, match="503"):
        await h.run(None)

    run = h.runs()[0]
    assert run.status == "failed"
    assert "AgentError: provider returned status 503" in (run.error or "")
    assert (run.attempts[0].node_id, run.attempts[0].status) == ("work", "error")


def test_step_names_a_node_and_an_unknown_node_is_a_clear_error(
    h: Harness[State, str, None],
) -> None:
    @h.step(node_id="renamed")
    def whatever(ctx: NodeContext[State, None]) -> str:
        return "x"

    assert h.node("renamed") is whatever
    with pytest.raises(HarnessError, match="unknown node"):
        h.node("nope")


async def test_ai_node_takes_its_model_from_the_argument_then_the_node_then_the_global() -> None:
    settings = HarnessSettings(
        model="prov/global",
        providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}},
        nodes={"draft": {"model": "prov/node"}},
    )
    h = Harness(state_type=State, output_type=str, name="essay", settings=settings)
    h._process = ScriptedProcess(lambda p: "ok")
    draft, arg, plain = (
        h.ai("draft", "hi"),
        h.ai("arg", "hi", model="prov/arg"),
        h.ai("plain", "hi"),
    )
    h.add(h.edge_from(h.start_node).to(draft), h.edge_from(draft).to(arg))
    h.add(h.edge_from(arg).to(plain), h.edge_from(plain).to(h.end_node))

    await h.run(None)

    assert [a.model for a in h.runs()[0].attempts] == ["prov/node", "prov/arg", "prov/global"]


async def test_ai_node_without_any_model_is_a_clear_error() -> None:
    h = Harness(state_type=State, output_type=str)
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
    monkeypatch.setenv("PI2PY_MODEL", "env/model")
    # Plain HarnessSettings() never reads PI2PY_* or pi2py.toml implicitly
    assert HarnessSettings().model is None
    assert HarnessSettings().providers == {}
    # Explicit from_env() loads overrides > PI2PY_* > .env > pi2py.toml
    assert HarnessSettings.from_env(model="arg/model").model == "arg/model"
    assert HarnessSettings.from_env().model == "env/model"
    settings = HarnessSettings.from_env()
    assert settings.node("work").model == "cfg/model"
    assert settings.providers["dianxian-note"].api_key == "secret"
    assert HarnessSettings.from_env().providers["dianxian-note"].payload()["apiKey"] == "secret"


def test_settings_embed_in_downstream_config_and_build_node_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import Field
    from pydantic_settings import BaseSettings, SettingsConfigDict
    from pydantic_settings.sources import TomlConfigSettingsSource

    cfg_file = tmp_path / "app.toml"
    cfg_file.write_text(
        '[agent]\nmodel = "prov/default"\n'
        '[agent.providers.prov]\napi = "openai-completions"\nbase_url = "https://x.test"\napi_key = "k"\n'
        '[agent.nodes.translate]\nmodel = "prov/strong"\nmax_tokens = 4096\n',
        encoding="utf-8",
    )
    # Even if PI2PY_MODEL is set in the environment, the downstream config owns loading.
    monkeypatch.setenv("PI2PY_MODEL", "should-not-leak")

    class AppSettings(BaseSettings):
        model_config = SettingsConfigDict(toml_file=cfg_file)
        agent: HarnessSettings = Field(default_factory=HarnessSettings)

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls,
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
        ):
            del env_settings, dotenv_settings, file_secret_settings
            return (init_settings, TomlConfigSettingsSource(settings_cls, toml_file=cfg_file))

    app = AppSettings()
    default_agent = app.agent.agent("other")
    translate_agent = app.agent.agent("translate", instructions="be crisp")
    assert default_agent._payload["model"] == "default"
    assert translate_agent._payload["model"] == "strong"
    assert translate_agent._payload["maxTokens"] == 4096


async def test_events_report_every_attempt_and_the_run(h: Harness[State, str, str]) -> None:
    h._process = ScriptedProcess()
    events: list[dict[str, Any]] = []
    h.on_event = events.append
    work = h.ai("work", "do {inputs}")

    fail = {"yes": True}

    @h.step
    def boom(ctx: NodeContext[State, None]) -> str:
        ctx.emit({"type": "progress", "done": True})  # a node's own progress event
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
        ("attempt_started", "boom", "running"),
        ("attempt_event", "boom", None),
        ("attempt_finished", "boom", "error"),
        ("run_finished", None, "failed"),
        ("attempt_started", "boom", "running"),
        ("attempt_event", "boom", None),
        ("attempt_finished", "boom", "completed"),
        ("attempt_started", "work", "running"),
        ("attempt_finished", "work", "completed"),
        ("run_finished", None, "completed"),
    ]
    assert events[0]["type"] == "attempt_started"
    assert (events[0]["run_id"], events[0]["seq"]) == (1, 1)
    assert events[2]["error"] == "ValueError: nope"
    assert events[-1]["output"] == "ok"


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


async def test_ai_node_streams_tidy_messages(h: Harness[State, str, str]) -> None:
    events: list[dict[str, Any]] = []
    h.on_event = events.append
    h._process = ScriptedProcess(lambda p: f"done {p['input']}", events=_streamed_events())
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    await h.run("x")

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
    # the last `set` per index is what a viewer that applies the patches ends up showing
    shown = {e["index"]: e["message"] for e in events if e.get("op") == "set"}
    assert list(shown.values()) == [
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
    assert "secret" not in json.dumps(shown)
    assert (events[0]["run_id"], events[0]["seq"]) == (1, 1)


async def test_function_node_has_no_messages(h: Harness[State, str, str]) -> None:
    events: list[dict[str, Any]] = []
    h.on_event = events.append
    work = h.step(lambda ctx: f"done {ctx.inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    await h.run("x")
    assert not [e for e in events if e["type"] == "attempt_messages"]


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
    assert "✓ work completed · 10→5 tok · $0.2500" in text
    assert f"run #{result.id} completed" in text
    assert h.on_event is None  # the chain is undone afterwards


async def test_mcp_servers_reach_the_agent_and_a_node_replaces_them() -> None:
    shared = McpServer(url="https://mcp.example/mcp")
    browser = McpServer(command="npx", args=["-y", "chrome-devtools-mcp"], tool_prefix="browser")
    settings = HarnessSettings(
        model="prov/m",
        providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}},
        mcp_servers=[shared],
        nodes={"browse": {"mcp_servers": [browser]}},
    )
    h = Harness(
        state_type=State,
        output_type=str,
        input_type=str,
        name="tools",
        settings=settings,
    )
    proc = ScriptedProcess(lambda p: "ok")
    h._process = proc
    plain, browse = h.ai("plain", "do"), h.ai("browse", "do")
    h.add(h.edge_from(h.start_node).to(plain), h.edge_from(plain).to(browse))
    h.add(h.edge_from(browse).to(h.end_node))

    await h.run("x")

    default, own = (r["mcpServers"] for r in proc.requests)
    assert default == [shared.payload()]
    assert own == [browser.payload()]


def test_mcp_servers_load_from_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pi2py.toml").write_text(
        '[[mcp_servers]]\nurl = "https://mcp.example/mcp"\ntool_prefix = "docs"\n', encoding="utf-8"
    )
    assert HarnessSettings.from_env().mcp_servers == [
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


class DictCache:
    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}

    def load(self, key: NodeKey) -> Any:
        return self.saved.get(key.digest)

    def save(self, key: NodeKey, output: Any) -> None:
        self.saved[key.digest] = output


async def test_cache_skips_nodes_whose_inputs_state_and_model_are_unchanged() -> None:
    h = Harness(
        state_type=State,
        output_type=str,
        cache=DictCache(),
        settings=HarnessSettings(
            model="prov/m", providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}}
        ),
    )
    h._process = ScriptedProcess(lambda p: f"draft of {p['input']}")
    calls: list[str] = []

    @h.step
    def collect(ctx: NodeContext[State, None]) -> str:
        calls.append(ctx.node_id)
        return "raw notes"

    draft = h.ai("draft", "Write about {inputs}")
    h.add(h.edge_from(h.start_node).to(collect), h.edge_from(collect).to(draft))
    h.add(h.edge_from(draft).to(h.end_node))

    first = await h.run(None, state=State(topic="graphs"))
    second = await h.run(None, state=State(topic="graphs"))
    await h.run(None, state=State(topic="trees"))

    assert calls == ["collect", "collect"]  # the first and the third run executed it
    assert [a.status for a in first.attempts] == ["completed", "completed"]
    assert [(a.node_id, a.status) for a in second.attempts] == [
        ("collect", "skipped"),
        ("draft", "skipped"),
    ]
    assert second.output == first.output == "draft of Write about raw notes"
    assert len(h._process.requests) == 2  # one model call per cache miss


def test_node_key_covers_node_inputs_state_and_model() -> None:
    base = NodeKey("draft", "raw notes", State(topic="graphs"), "prov/m")
    assert base.digest == NodeKey("draft", "raw notes", State(topic="graphs"), "prov/m").digest
    assert base.digest != NodeKey("draft", "raw notes", State(topic="trees"), "prov/m").digest
    assert base.digest != NodeKey("draft", "other", State(topic="graphs"), "prov/m").digest
    assert base.digest != NodeKey("polish", "raw notes", State(topic="graphs"), "prov/m").digest
    assert base.digest != NodeKey("draft", "raw notes", State(topic="graphs"), "prov/x").digest


async def test_verbose_run_prints_a_skipped_node(tmp_path: Path) -> None:
    from rich.console import Console

    from pi2py.harness.print import HarnessPrinter

    cache = DictCache()
    cache.save(NodeKey("work", "x", None, "prov/m"), "done x")
    h = Harness(
        state_type=None, output_type=str, cache=cache, settings=HarnessSettings(model="prov/m")
    )
    h._process = ScriptedProcess(lambda p: f"done {p['input']}")
    work = h.ai("work", "do {inputs}")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    console = Console(record=True, width=120, force_terminal=False)
    with HarnessPrinter(h, console=console).installed(True):
        result = await h.run("x")
    text = console.export_text()
    assert "· work skipped (cache)" in text
    assert result.output == "done x"
    assert h._process.requests == []  # the model was never asked


# --- regression coverage for the reviewed defects ----------------------------


def test_message_log_extend_returns_the_set_patches() -> None:
    log = MessageLog()
    ops = log.extend(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "yo"}]},
        ]
    )
    assert [(op["op"], op["index"]) for op in ops] == [("set", 0), ("set", 1)]
    assert ops[1]["message"] == {
        "role": "assistant",
        "model": None,
        "blocks": [{"type": "text", "text": "yo"}],
    }


async def test_node_session_setting_survives_an_unset_ai_session_argument() -> None:
    settings = HarnessSettings(
        model="prov/m",
        providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}},
        nodes={"talk": {"session": True}},
    )
    h = Harness(state_type=State, output_type=str, settings=settings)
    proc = ScriptedProcess(lambda p: f"done {p['input']}")
    h._process = proc
    talk, off = h.ai("talk", "hi"), h.ai("talk2", "hi", session=False)
    h.add(h.edge_from(h.start_node).to(talk), h.edge_from(talk).to(off))
    h.add(h.edge_from(off).to(h.end_node))
    await h.run(None)
    shared_first, shared_second = proc.requests
    assert shared_second["messages"][: len(shared_first["messages"])] == shared_first["messages"]


def test_node_skills_fall_back_to_the_harness_default() -> None:
    settings = HarnessSettings(skills=[Path("/global/skills")], nodes={"explicit": {"skills": []}})
    assert settings.node("unset").skills == [Path("/global/skills")]
    assert settings.node("explicit").skills == []
    assert NodeSettings().skills is None


async def test_two_asks_in_one_attempt_share_one_message_log() -> None:
    h = Harness(
        state_type=State,
        output_type=str,
        settings=HarnessSettings(
            model="prov/m", providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}}
        ),
    )
    turn = [{"role": "assistant", "content": [{"type": "text", "text": "m"}]}]
    h._process = ScriptedProcess(lambda p: '{"total": 1}', new_messages=turn)
    events: list[dict[str, Any]] = []
    h.on_event = events.append

    @h.step
    async def talk(ctx: NodeContext[State, None]) -> str:
        await ctx.ask("a", output=Score)
        return str((await ctx.ask("b", output=Score)).structured_output)

    h.add(h.edge_from(h.start_node).to(talk), h.edge_from(talk).to(h.end_node))
    await h.run(None)
    patches = [e for e in events if e["type"] == "attempt_messages"]
    assert [e["index"] for e in patches] == [0, 1]  # the second ask appends, not restarts


async def test_session_ask_with_new_settings_fails_loudly() -> None:
    h = Harness(
        state_type=State,
        output_type=str,
        settings=HarnessSettings(
            model="prov/m",
            providers={
                "prov": {"apiKey": "k", "baseUrl": "https://x.example"},
                "other": {"apiKey": "k", "baseUrl": "https://x.example"},
            },
        ),
    )
    h._process = ScriptedProcess(lambda p: "ok")

    @h.step
    async def talk(ctx: NodeContext[State, None]) -> str:
        await ctx.ask("first", session=True)
        return (await ctx.ask("second", session=True, model="other/m2")).content

    h.add(h.edge_from(h.start_node).to(talk), h.edge_from(talk).to(h.end_node))
    with pytest.raises(HarnessError, match="different model"):
        await h.run(None)


async def test_session_agents_are_dropped_when_the_run_ends() -> None:
    h = Harness(
        state_type=State,
        output_type=str,
        settings=HarnessSettings(
            model="prov/m",
            providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}},
            nodes={"talk": {"session": True}},
        ),
    )
    proc = ScriptedProcess(lambda p: "ok")
    h._process = proc

    @h.step
    async def talk(ctx: NodeContext[State, None]) -> str:
        return (await ctx.ask("hi")).content

    h.add(h.edge_from(h.start_node).to(talk), h.edge_from(talk).to(h.end_node))
    await h.run(None)
    await h.run(None)
    assert proc.requests[1]["messages"] == proc.requests[0]["messages"]  # per-run session
    assert h._agents == {}
    assert h._session_cfgs == {}


async def test_failed_process_start_leaves_no_process_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pi2py.harness.graph as graph_mod

    class BrokenProcess:
        async def start(self) -> None:
            raise RuntimeError("no node")

    monkeypatch.setattr(graph_mod, "PiProcess", BrokenProcess)
    h = Harness(
        state_type=State,
        output_type=str,
        settings=HarnessSettings(
            model="prov/m", providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}}
        ),
    )
    work = h.ai("work", "do")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))
    with pytest.raises(RuntimeError, match="no node"):
        await h.run(None)
    assert h._process is None  # a failed start does not leave a broken instance


async def test_concurrent_verbose_runs_do_not_mutate_harness_on_event(
    h: Harness[State, str, str],
) -> None:
    """verbose=True must attach its printer per run without mutating harness.on_event."""
    import asyncio

    seen_listeners: list[Any] = []
    events: list[dict[str, Any]] = []
    h.on_event = events.append
    original_listener = h.on_event

    @h.step
    async def slow(ctx: NodeContext[State, str]) -> str:
        seen_listeners.append(h.on_event)
        await asyncio.sleep(0.02)
        return f"ok:{ctx.inputs}"

    h.add(h.edge_from(h.start_node).to(slow), h.edge_from(slow).to(h.end_node))
    r1, r2 = await asyncio.gather(h.run("a", verbose=True), h.run("b", verbose=True))
    assert (r1.output, r2.output) == ("ok:a", "ok:b")
    assert all(listener is original_listener for listener in seen_listeners)
    assert h.on_event is original_listener
    assert len([e for e in events if e["type"] == "run_finished"]) == 2


async def test_harness_replaces_dead_sidecar_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Harness's own PiProcess dies, the next run must close it and spawn a fresh one."""
    import pi2py.harness.graph as graph_mod
    from pi2py.transport import PiProcess

    spawned: list[FakePiProcess] = []

    class FakePiProcess(PiProcess):
        def __init__(self) -> None:
            super().__init__()
            self._fake_alive = False
            self.closed = False
            spawned.append(self)

        @property
        def alive(self) -> bool:
            return self._fake_alive

        async def start(self) -> None:
            self._fake_alive = True

        async def request(self, command, payload=None, *, timeout=None, on_event=None):  # noqa: ASYNC109
            return {
                "content": f"from-{len(spawned)}",
                "messages": [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]}],
                "newMessages": [],
            }

        async def close(self, timeout: float = 5.0) -> None:  # noqa: ASYNC109
            self._fake_alive = False
            self.closed = True

    monkeypatch.setattr(graph_mod, "PiProcess", FakePiProcess)
    h = Harness(
        state_type=State,
        output_type=str,
        settings=HarnessSettings(
            model="prov/m", providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}}
        ),
    )
    work = h.ai("work", "do")
    h.add(h.edge_from(h.start_node).to(work), h.edge_from(work).to(h.end_node))

    first = await h.run(None)
    assert first.output == "from-1"
    # Simulate sidecar crash
    spawned[0]._fake_alive = False
    second = await h.run(None)
    assert second.output == "from-2"
    assert spawned[0].closed
    assert len(spawned) == 2


async def test_harness_chain_route_tools_max_tokens_usage_and_console() -> None:
    import io

    from rich.console import Console

    from pi2py.harness import HarnessPrinter

    assert HarnessPrinter is not None

    def echo(text: str) -> str:
        """Echo text."""
        return text

    proc = ScriptedProcess(
        lambda p: f"ok:{p['maxTokens']}:{[t['name'] for t in p.get('tools', [])]}"
    )
    h = Harness(
        state_type=State,
        output_type=str,
        settings=HarnessSettings(
            model="prov/m",
            providers={"prov": {"apiKey": "k", "baseUrl": "https://x.example"}},
        ),
        process=proc,
    )
    work = h.ai("work", "go", tools=[echo], max_tokens=256)
    h.chain(work)

    buf = io.StringIO()
    console = Console(file=buf, width=80, force_terminal=False)
    result = await h.run(None, verbose=True, console=console)
    assert result.output == "ok:256:['echo']"
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 5
    assert result.usage.cost == 0.25
    assert "work" in buf.getvalue()
    assert "direction LR" in h.render(direction="LR") or "LR" in h.render(direction="LR")


async def test_harness_route_helper_wires_conditional_branches() -> None:
    h = Harness(state_type=State, output_type=str)

    @h.step
    def decide(ctx: NodeContext[State, None]) -> str:
        ctx.state.seen += 1
        return "retry" if ctx.state.seen < 2 else "done"

    @h.step
    def finish(ctx: NodeContext[State, None]) -> str:
        return f"seen={ctx.state.seen}"

    h.add(h.edge_from(h.start_node).to(decide))
    h.route("decide", {"retry": "decide", "done": "finish"})
    h.add(h.edge_from(finish).to(h.end_node))

    result = await h.run(None)
    assert result.output == "seen=2"
