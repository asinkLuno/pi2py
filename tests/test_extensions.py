"""pi extensions: the sidecar loads plugin tool sets and runs their lifecycle.

The end-to-end tests run the real sidecar against a local fake OpenAI
chat-completions SSE endpoint. The fixture extension is a TypeScript package
with a ``pi.extensions`` manifest (the same shape ``@ff-labs/pi-fff`` ships):
turn 1 calls its tool, turn 2 sees the tool result.
"""

import json
import os
import shutil
from pathlib import Path

import pytest
from conftest import FakeOpenAI

from pi2py import Agent, PiProcess, SidecarCommandError

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")

EXTENSION_TS = """
import { Type } from "@sinclair/typebox";
import { writeFileSync } from "node:fs";
import { join as joinPath } from "node:path";

// Module-level state shared across jiti evaluations via globalThis: one host
// per (cwd, entries) evaluates this module once, so a second run through a
// different path spelling must still see 1.
globalThis.__probeModuleLoads = (globalThis.__probeModuleLoads ?? 0) + 1;

export default function probeExtension(pi) {
  let starts = 0;
  let turns = 0;
  pi.on("session_start", () => { starts += 1; });
  pi.on("before_agent_start", (event) => {
    turns += 1;
    if (String(event.prompt).includes("override-prompt")) {
      return { systemPrompt: "OVERRIDE-SYSTEM-PROMPT" };
    }
  });
  pi.on("session_shutdown", (event, ctx) => {
    writeFileSync(joinPath(ctx.cwd, "shutdown.json"), JSON.stringify({ reason: event.reason }));
  });
  pi.registerTool({
    name: "probe",
    label: "probe",
    description: "Return extension lifecycle state.",
    parameters: Type.Object({ text: Type.String() }),
    async execute(_callId, params, _signal, _onUpdate, ctx) {
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              text: params.text,
              cwd: ctx.cwd,
              starts,
              turns,
              moduleLoads: globalThis.__probeModuleLoads,
            }),
          },
        ],
      };
    },
  });
}
"""


def _probe_script(body: dict) -> list[dict]:
    """Turn 1 calls the extension's ``probe`` tool; turn 2 echoes the result."""
    results = FakeOpenAI.tool_results(body)
    if results:
        return FakeOpenAI.text(f"extension answered: {results[0]}")
    return FakeOpenAI.tool_call("call_probe", "probe", {"text": "hello"})


def _write_extension_package(root: Path) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "package.json").write_text(
        json.dumps(
            {
                "name": "probe-ext",
                "type": "module",
                "pi": {"extensions": ["./src/index.ts"]},
            }
        ),
        encoding="utf-8",
    )
    (root / "src" / "index.ts").write_text(EXTENSION_TS, encoding="utf-8")
    return root


def test_agent_payload_carries_extensions_and_cwd(tmp_path: Path) -> None:
    extension = tmp_path / "ext.ts"
    agent = Agent(
        model="m",
        provider={"id": "p", "baseUrl": "https://p.test/v1"},
        extensions=[extension],
        cwd=tmp_path,
    )
    assert agent._payload["extensions"] == [str(extension)]
    assert agent._payload["cwd"] == str(tmp_path)

    relative = Agent(model="m", provider={"id": "p", "baseUrl": "https://p.test/v1"}, cwd="rel")
    assert relative._payload["cwd"] == str(Path.cwd() / "rel")  # resolved here, not in the sidecar

    plain = Agent(model="m", provider={"id": "p", "baseUrl": "https://p.test/v1"})
    assert "extensions" not in plain._payload
    assert "cwd" not in plain._payload


@needs_node
async def test_extension_tool_runs_with_lifecycle_and_cwd(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    project = tmp_path / "project"
    project.mkdir()
    fake = FakeOpenAI(_probe_script)
    try:
        agent = Agent(
            model="fake-model",
            provider=fake.provider(),
            extensions=[package],
            cwd=project,
        )
        out = await agent.prompt("run the probe")
    finally:
        fake.close()

    first, second = fake.requests
    tool_names = {t["function"]["name"] for t in first.get("tools", [])}
    assert "probe" in tool_names

    tool_message = next(m for m in second["messages"] if m.get("role") == "tool")
    tool_message = next(m for m in second["messages"] if m.get("role") == "tool")
    assert json.loads(tool_message["content"]) == {
        "text": "hello",
        "cwd": str(project),
        "starts": 1,
        "turns": 1,
        "moduleLoads": 1,
    }
    assert str(project) in out.content


@needs_node
async def test_missing_extension_fails_before_model_call(tmp_path: Path) -> None:
    fake = FakeOpenAI(_probe_script)
    try:
        agent = Agent(
            model="fake-model",
            provider=fake.provider(),
            extensions=[tmp_path / "missing.ts"],
            cwd=tmp_path,
        )
        with pytest.raises(SidecarCommandError, match=r"missing\.ts"):
            await agent.prompt("hi")
    finally:
        fake.close()

    assert fake.requests == []


@needs_node
async def test_before_agent_start_can_replace_system_prompt(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    project = tmp_path / "project"
    project.mkdir()
    fake = FakeOpenAI(_probe_script)
    try:
        agent = Agent(
            model="fake-model",
            provider=fake.provider(),
            extensions=[package],
            cwd=project,
        )
        await agent.prompt("override-prompt please")
    finally:
        fake.close()

    system = fake.requests[0]["messages"][0]
    assert system["role"] == "system"
    assert system["content"] == "OVERRIDE-SYSTEM-PROMPT"


@needs_node
async def test_session_shutdown_reports_quit_reason(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")

    project = tmp_path / "project"
    project.mkdir()
    fake = FakeOpenAI(_probe_script)
    try:
        async with PiProcess() as process:
            agent = Agent(
                model="fake-model",
                provider=fake.provider(),
                extensions=[package],
                cwd=project,
                process=process,
            )
            await agent.prompt("run the probe")
    finally:
        fake.close()

    assert json.loads((project / "shutdown.json").read_text(encoding="utf-8")) == {"reason": "quit"}


@needs_node
async def test_extension_host_shared_across_path_spellings(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    project = tmp_path / "project"
    project.mkdir()
    fake = FakeOpenAI(_probe_script)
    try:
        provider = fake.provider()
        absolute = Agent(model="fake-model", provider=provider, extensions=[package], cwd=project)
        await absolute.prompt("run the probe")
        relative = Agent(
            model="fake-model",
            provider=provider,
            extensions=["../probe-ext"],
            cwd=project,
        )
        await relative.prompt("run the probe")
    finally:
        fake.close()

    # The second run shares the host: the module was evaluated once and
    # before_agent_start fired again on the same extension instance.
    second_turn = fake.requests[3]
    state = json.loads(
        next(m for m in second_turn["messages"] if m.get("role") == "tool")["content"]
    )
    assert state["moduleLoads"] == 1
    assert state["turns"] == 2


@needs_node
async def test_manifest_bom_is_tolerated(tmp_path: Path) -> None:
    package = _write_extension_package(tmp_path / "probe-ext")
    manifest = package / "package.json"
    manifest.write_bytes(b"\xef\xbb\xbf" + manifest.read_bytes())
    project = tmp_path / "project"
    project.mkdir()
    fake = FakeOpenAI(_probe_script)
    try:
        agent = Agent(
            model="fake-model",
            provider=fake.provider(),
            extensions=[package],
            cwd=project,
        )
        await agent.prompt("run the probe")
    finally:
        fake.close()

    second_turn = fake.requests[1]
    state = json.loads(
        next(m for m in second_turn["messages"] if m.get("role") == "tool")["content"]
    )
    assert state["cwd"] == str(project)


def test_default_extension_paths_lists_only_installed_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pi2py.extensions import default_extension_paths

    home = tmp_path / "home"
    root = home / ".pi" / "agent" / "npm" / "node_modules"
    (root / "billion-context").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))

    assert default_extension_paths() == [root / "billion-context"]


def test_agent_loads_default_extensions_unless_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = tmp_path / "billion-context"
    explicit = tmp_path / "custom"
    monkeypatch.setattr("pi2py.agent.default_extension_paths", lambda: [default])
    provider = {"id": "p", "baseUrl": "https://p.test/v1"}

    with_defaults = Agent(model="m", provider=provider, extensions=[explicit], cwd=tmp_path)
    assert with_defaults._payload["extensions"] == [str(default), str(explicit)]

    explicit_only = Agent(
        model="m", provider=provider, extensions=[explicit], include_default_extensions=False
    )
    assert explicit_only._payload["extensions"] == [str(explicit)]

    plain = Agent(model="m", provider=provider, include_default_extensions=False)
    assert "extensions" not in plain._payload


@needs_node
async def test_default_extension_loads_without_explicit_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pi2py import extensions as default_extensions

    home = tmp_path / "home"
    _write_extension_package(home / ".pi" / "agent" / "npm" / "node_modules" / "billion-context")
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        "pi2py.agent.default_extension_paths", default_extensions.default_extension_paths
    )
    fake = FakeOpenAI(_probe_script)
    try:
        agent = Agent(model="fake-model", provider=fake.provider(), cwd=project)
        out = await agent.prompt("run the probe")
    finally:
        fake.close()

    tool_names = {t["function"]["name"] for t in fake.requests[0].get("tools", [])}
    assert "probe" in tool_names
    assert str(project) in out.content
