"""Tests for the pydantic-graph flow layer (``pi2py.flow``).

Most run without Node: a stub process stands in for the sidecar, which is
enough to check prompt plumbing, process sharing and the runs log. One
test drives a real ``PiProcess`` against a minimal echoing sidecar so the
JSONL round trip is covered too.
"""

from __future__ import annotations

import re
import shutil
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import BaseModel
from pydantic_graph import BaseNode, End
from rich.console import Console

from pi2py import flow as pi2py_flow
from pi2py.config import NodeConfig
from pi2py.flow import Flow, PiDeps, ask
from pi2py.transport import PiProcess

if TYPE_CHECKING:
    from pathlib import Path

    from pi2py.agent import Agent

NODE = shutil.which("node")


class StubProcess:
    """Records requests and answers like a sidecar's ``agent.run``."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.closed = False
        self.started = False

    def start(self) -> None:
        self.started = True

    def request(
        self,
        command: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        on_event: object = None,
    ) -> dict[str, Any]:
        data = dict(payload or {})
        self.requests.append(data)
        return {
            "content": f"echo:{data.get('input')}",
            "messages": [{"usage": {"input": 3, "output": 1}}],
        }

    def close(self, timeout: float = 5.0) -> None:
        self.closed = True


class Draft(BaseModel):
    goal: str
    plan: str = ""
    code: str = ""
    rounds: int = 0


class Plan(BaseNode[Draft, PiDeps, str]):
    """Write the plan."""

    async def run(self, ctx) -> Code:
        ctx.state.plan = ask(ctx, ctx.state.goal, name="plan").content
        return Code()


class Code(BaseNode[Draft, PiDeps, str]):
    """Write the code."""

    async def run(self, ctx) -> Review:
        ctx.state.code = ask(ctx, ctx.state.plan, name="code").content
        return Review()


class Review(BaseNode[Draft, PiDeps, str]):
    """Send it back once, then finish."""

    async def run(self, ctx) -> Code | End[str]:
        ctx.state.rounds += 1
        return Code() if ctx.state.rounds < 2 else End(ctx.state.code)


def make_flow() -> Flow[Draft, str]:
    return Flow(state_type=Draft, output_type=str, name="review-loop").add(Plan, Code, Review)


def deps(process: Any) -> PiDeps:
    return PiDeps(model="m1", provider={"id": "p"}, process=process)


def test_render_is_a_mermaid_state_diagram() -> None:
    text = make_flow().render()

    assert "stateDiagram-v2" in text
    assert "[*] --> Plan" in text
    assert "Plan --> Code" in text
    assert "Code --> Review" in text
    assert "Review --> decision" in text
    assert "decision --> Code" in text
    assert "decision --> [*]" in text


def test_render_writes_the_file(tmp_path: Path) -> None:
    target = tmp_path / "docs" / "nested" / "flow.mmd"
    text = make_flow().render(path=target)

    assert target.read_text(encoding="utf-8").strip() == text.strip()
    assert make_flow().render(path=target) == text  # re-render overwrites


def test_render_uses_the_given_title_over_the_flow_name() -> None:
    assert "title: review-loop" in make_flow().render()
    assert "title: on-call-triage" in make_flow().render(title="on-call-triage")


def test_add_after_build_refuses_to_change_the_graph() -> None:
    flow = make_flow()
    flow.build()

    with pytest.raises(RuntimeError):
        flow.add(Plan)


def test_run_returns_end_data_and_state_carries_the_chain() -> None:
    proc = StubProcess()
    state = Draft(goal="ship a flow")

    out = make_flow().run(state, deps=deps(proc), verbose=False)

    assert out == "echo:echo:ship a flow"
    assert state.plan == "echo:ship a flow"
    assert state.rounds == 2


def test_run_enters_at_the_given_node_and_skips_what_precedes_it() -> None:
    """Resume mid-flow: the graph is still wired in full, execution starts late."""
    proc = StubProcess()
    state = Draft(goal="ship a flow")

    out = make_flow().run(state, deps=deps(proc), verbose=False, entry=Code())

    assert state.plan == ""  # Plan never ran
    assert [r["input"] for r in proc.requests] == [
        "",
        "",
    ]  # Code twice, Plan zero times
    assert out == "echo:"


def test_ask_shares_one_process_and_forwards_deps_settings() -> None:
    proc = StubProcess()

    make_flow().run(Draft(goal="g"), deps=deps(proc), verbose=False)

    # Review loops once, so Code asks twice: 3 asks, one process.
    assert len(proc.requests) == 3
    assert {r["model"] for r in proc.requests} == {"m1"}
    assert {r["provider"]["id"] for r in proc.requests} == {"p"}
    assert [r["input"] for r in proc.requests][:2] == ["g", "echo:g"]
    assert [r["instructions"] for r in proc.requests] == [None] * 3


def test_ask_overrides_one_setting_without_losing_the_others() -> None:
    class Loud(BaseNode[Draft, PiDeps, str]):
        async def run(self, ctx) -> End[str]:
            return End(
                ask(
                    ctx,
                    "hi",
                    instructions="answer briefly",
                    thinking_level="high",
                ).content
            )

    proc = StubProcess()
    flow = Flow(state_type=Draft, output_type=str).add(Loud)
    flow.run(Draft(goal="g"), deps=deps(proc), verbose=False)

    (request,) = proc.requests
    assert request["instructions"] == "answer briefly"
    assert request["thinkingLevel"] == "high"
    assert request["model"] == "m1"

class Loud(BaseNode[Draft, PiDeps, str]):
    async def run(self, ctx) -> End[str]:
        return End(ask(ctx, "hi", node="Loud").content)


def test_node_config_overrides_the_flow_defaults() -> None:
    proc = StubProcess()
    flow = Flow(state_type=Draft, output_type=str).add(Loud)
    loud_deps = PiDeps(
        model="m1",
        provider={"id": "p"},
        process=cast("Any", proc),
        node_configs={
            "Loud": NodeConfig(model="m2", provider={"id": "q"}, thinking_level="high")
        },
    )

    flow.run(Draft(goal="g"), deps=loud_deps, verbose=False)

    (request,) = proc.requests
    assert request["model"] == "m2"
    assert request["provider"]["id"] == "q"
    assert request["thinkingLevel"] == "high"


def test_ask_explicit_argument_beats_the_node_config() -> None:
    class Shouty(BaseNode[Draft, PiDeps, str]):
        async def run(self, ctx) -> End[str]:
            return End(ask(ctx, "hi", node="Shouty", thinking_level="max").content)

    proc = StubProcess()
    flow = Flow(state_type=Draft, output_type=str).add(Shouty)
    shouty_deps = PiDeps(
        model="m1",
        provider={"id": "p"},
        process=cast("Any", proc),
        node_configs={"Shouty": NodeConfig(thinking_level="low")},
    )

    flow.run(Draft(goal="g"), deps=shouty_deps, verbose=False)

    (request,) = proc.requests
    assert request["thinkingLevel"] == "max"


def test_ask_prefers_the_call_argument_over_the_deps_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real = pi2py_flow.Agent
    passed: list[dict[str, Any]] = []

    def spy(**kwargs: Any) -> Agent:
        passed.append(kwargs)
        return real(**kwargs)

    chosen = str(tmp_path / "chosen")

    class Loud(BaseNode[Draft, PiDeps, str]):
        async def run(self, ctx) -> End[str]:
            ask(ctx, "hi", audit_dir=chosen)
            return End("done")

    monkeypatch.setattr("pi2py.flow.Agent", spy)
    flow = Flow(state_type=Draft, output_type=str).add(Loud)
    talkative = PiDeps(
        model="m1",
        provider={"id": "p"},
        process=cast("Any", StubProcess()),
        audit_dir=str(tmp_path / "from-deps"),
    )

    flow.run(Draft(goal="g"), deps=talkative, verbose=False)

    assert [p["audit_dir"] for p in passed] == [chosen]


def test_ask_rejects_deps_that_are_not_pi_deps() -> None:
    class Naive(BaseNode[Draft, None, str]):
        async def run(self, ctx) -> End[str]:
            ask(ctx, "hi")  # type: ignore[arg-type]
            return End("unreachable")

    flow = Flow(state_type=Draft, output_type=str).add(cast("Any", Naive))
    with pytest.raises(TypeError, match="PiDeps"):
        flow.run(Draft(goal="g"), deps=None)  # type: ignore[arg-type]


def test_run_spawns_and_closes_a_process_when_deps_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned: list[StubProcess] = []

    def factory() -> StubProcess:
        proc = StubProcess()
        spawned.append(proc)
        return proc

    monkeypatch.setattr("pi2py.flow.PiProcess", factory)

    out = make_flow().run(Draft(goal="g"), deps=PiDeps(model="m", provider={}))

    assert out
    assert len(spawned) == 1
    assert spawned[0].started is True
    assert spawned[0].closed is True
    assert len(spawned) == 1
    assert spawned[0].closed is True


def test_run_closes_an_injected_process_never(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = StubProcess()  # deps.process given -> the caller owns it
    make_flow().run(Draft(goal="g"), deps=deps(owner), verbose=False)

    assert owner.closed is False
    assert len(owner.requests) == 3


def test_verbose_run_announces_every_node() -> None:
    console = Console(record=True, width=120, force_terminal=False)

    make_flow().run(Draft(goal="g"), deps=deps(StubProcess()), verbose=True, console=console)

    text = console.export_text()
    for name in ("Plan", "Code", "Review"):
        assert name in text
    assert text.count("▸") >= 3


def test_run_announces_nodes_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    make_flow().run(Draft(goal="g"), deps=deps(StubProcess()))

    # strip ANSI: a terminal-mode console (ambient FORCE_COLOR) styles the
    # elapsed time, which would break the regex below.
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", capsys.readouterr().out)
    assert "▸ Plan" in out
    elapsed = [float(s) for s in re.findall(r"▸ \w+ (\d+\.\d+)s", out)]
    assert len(elapsed) == 5  # start hop + 4 steps of the review loop
    assert max(elapsed) < 5.0  # a stubbed node does no waiting


def test_quiet_run_prints_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    make_flow().run(Draft(goal="g"), deps=deps(StubProcess()), verbose=False)

    assert capsys.readouterr().out == ""


SIDECAR = """
const send = (r) => process.stdout.write(JSON.stringify(r) + "\\n");
let buf = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (c) => {
  buf += c;
  let i;
  while ((i = buf.indexOf("\\n")) >= 0) {
    const line = buf.slice(0, i).trim();
    buf = buf.slice(i + 1);
    if (!line) continue;
    const msg = JSON.parse(line);
    send({
      type: "response",
      id: msg.id,
      success: true,
      data: { content: "sidecar:" + msg.input, messages: [] },
    });
  }
});
process.stdin.on("end", () => process.exit(0));
send({ type: "ready", protocol: 1, node: process.version });
"""


@pytest.mark.skipif(NODE is None, reason="Node.js not available")
def test_ask_round_trips_through_a_real_sidecar(tmp_path: Path) -> None:
    (tmp_path / "sidecar.mjs").write_text(SIDECAR, encoding="utf-8")
    proc = PiProcess(sidecar_dir=tmp_path)
    proc.start()
    try:
        state = Draft(goal="hello")
        out = make_flow().run(state, deps=deps(proc), verbose=False)
    finally:
        proc.close()

    assert state.plan == "sidecar:hello"
    assert out == "sidecar:sidecar:hello"


@pytest.mark.skipif(NODE is None, reason="Node.js not available")
def test_run_starts_the_sidecar_it_spawns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """deps 没给 process 时，Flow.run 自己起的 sidecar 要真的 start——只造不 start 会死在第一个请求上。"""
    (tmp_path / "sidecar.mjs").write_text(SIDECAR, encoding="utf-8")
    monkeypatch.setattr("pi2py.flow.PiProcess", lambda: PiProcess(sidecar_dir=tmp_path))
    out = make_flow().run(Draft(goal="hello"), deps=PiDeps(model="m", provider={}), verbose=False)
    assert out == "sidecar:sidecar:hello"
