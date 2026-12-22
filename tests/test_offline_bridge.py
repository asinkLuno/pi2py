"""Offline behavioral tests for bridge reliability, lifecycle, and edge cases.

All tests here run without network access or npm install: they exercise the
Python transport/agent/render/node/install layers directly or against minimal
local Node scripts.
"""

import asyncio
import json
import os
import shutil
import stat
import time
from pathlib import Path
lazy from collections.abc import AsyncIterator

import pytest
from rich.console import Console

from pi2py import (
    Agent,
    McpServer,
    PiProcess,
    PiProcessError,
    RunPrinter,
    SidecarTimeout,
    ensure_sidecar,
)
from pi2py._install import SidecarInstallError
from pi2py._node import _candidates
from pi2py.agent import AgentEvent, EventStream, Reply, Usage

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")
REAL_SIDECAR = Path(__file__).resolve().parent.parent / "src" / "pi2py" / "node"


def _audit_files(directory: Path) -> set[str]:
    """Content of every audit file in ``directory``, sorted by file name."""
    files = sorted(directory.glob("*.jsonl"))
    assert len(files) == 2
    return {json.loads(f.read_text(encoding="utf-8"))["content"] for f in files}


def _write_sidecar(directory: Path, body: str) -> Path:
    (directory / "sidecar.mjs").write_text(body, encoding="utf-8")
    return directory


# --- transport lifecycle & concurrency -------------------------------------


@needs_node
async def test_start_fails_fast_when_sidecar_crashes_immediately(tmp_path: Path) -> None:
    _write_sidecar(
        tmp_path,
        'process.stderr.write("boom on boot\\n"); process.exit(42);\n',
    )
    proc = PiProcess(sidecar_dir=tmp_path, startup_timeout=10.0)
    t0 = time.monotonic()
    with pytest.raises(PiProcessError, match="boom on boot"):
        await proc.start()
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"start() hung {elapsed:.2f}s instead of failing fast"
    assert not proc.alive


@needs_node
async def test_agent_recovers_after_initial_start_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    class FlakyProcess(PiProcess):
        async def start(self) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise PiProcessError("transient boot failure")
            await super().start()

    # Use a minimal echo-like sidecar that handles agent.run offline.
    _write_sidecar(
        tmp_path,
        """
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
            send({ type: "response", id: msg.id, success: true, data: { content: "ok", messages: [] } });
          }
        });
        process.stdin.on("end", () => process.exit(0));
        send({ type: "ready", protocol: 2, node: process.version });
        """,
    )
    assert REAL_SIDECAR.is_dir()
    monkeypatch.setattr(
        "pi2py.transport.PiProcess",
        lambda: FlakyProcess(sidecar_dir=tmp_path),
    )
    agent = Agent(model="m", provider={"id": "p", "baseUrl": "http://localhost:9"})
    with pytest.raises(PiProcessError, match="transient boot failure"):
        await agent.prompt("first")
    # Second call must retry spawning instead of reusing a broken PiProcess.
    out = await agent.prompt("second")
    assert out.content == "ok"


@needs_node
async def test_timeout_sends_abort_and_drops_stale_events(tmp_path: Path) -> None:
    """When a request times out, sidecar receives abort and late events do not
    leak to the global on_event handler."""
    _write_sidecar(
        tmp_path,
        """
        const send = (r) => process.stdout.write(JSON.stringify(r) + "\\n");
        let aborted = false;
        let activeTimer = null;
        let activeResolve = null;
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
            if (msg.type === "abort") {
              aborted = true;
              if (activeTimer) clearTimeout(activeTimer);
              if (activeResolve) activeResolve();
              continue;
            }
            if (msg.type === "slow") {
              new Promise((resolve) => {
                activeResolve = resolve;
                activeTimer = setTimeout(resolve, 5000);
              }).then(() => {
                send({ type: "event", kind: "agent", id: msg.id, event: { type: "late" } });
                send({ type: "response", id: msg.id, success: false, error: "aborted" });
              });
              continue;
            }
            if (msg.type === "was_aborted") {
              send({ type: "response", id: msg.id, success: true, data: { aborted } });
            }
          }
        });
        process.stdin.on("end", () => process.exit(0));
        send({ type: "ready", protocol: 2, node: process.version });
        """,
    )
    global_events: list[dict] = []
    async with PiProcess(sidecar_dir=tmp_path, on_event=global_events.append) as proc:
        with pytest.raises(SidecarTimeout):
            await proc.request("slow", timeout=0.15, on_event=lambda _: None)
        # Subsequent request succeeds quickly because abort unblocked slow work.
        res = await proc.request("was_aborted", timeout=2.0)
        assert res["aborted"] is True
    assert global_events == []


@needs_node
async def test_concurrent_close_and_request_never_raises_value_error(tmp_path: Path) -> None:
    _write_sidecar(
        tmp_path,
        """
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
            send({ type: "response", id: msg.id, success: true, data: { ok: true } });
          }
        });
        process.stdin.on("end", () => process.exit(0));
        send({ type: "ready", protocol: 2, node: process.version });
        """,
    )
    unexpected: list[BaseException] = []
    for _ in range(10):
        proc = PiProcess(sidecar_dir=tmp_path)
        await proc.start()

        async def hammer(p: PiProcess = proc) -> None:
            for _ in range(20):
                try:
                    await p.request("ping", timeout=2.0)
                except PiProcessError:
                    return
                except BaseException as exc:  # noqa: BLE001
                    unexpected.append(exc)
                    return
                await asyncio.sleep(0)

        task = asyncio.create_task(hammer())
        await asyncio.sleep(0.002)
        await proc.close()
        await asyncio.wait_for(task, timeout=5.0)


@needs_node
def test_sidecar_stdin_end_drains_inflight_command() -> None:
    """Real sidecar.mjs must finish an in-flight command before exiting on stdin EOF."""
    import subprocess

    assert NODE is not None
    script = Path(__file__).resolve().parent.parent / "src" / "pi2py" / "node" / "sidecar.mjs"
    # Send a ping immediately followed by stdin EOF (without trailing LF);
    # response must still arrive before exit.
    res = subprocess.run(
        [NODE, str(script)],
        input='{"id":"1","type":"ping"}',
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    records = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
    assert any(
        r.get("type") == "response" and r.get("id") == "1" and r.get("success") is True
        for r in records
    ), f"missing ping response before exit; got: {records}"


@needs_node
def test_sidecar_rejects_non_object_line_without_dying() -> None:
    """A scalar JSON line (e.g. `null`) must get an error response, not kill
    the sidecar with an uncaught TypeError in the stdin data listener."""
    import subprocess

    assert NODE is not None
    script = Path(__file__).resolve().parent.parent / "src" / "pi2py" / "node" / "sidecar.mjs"
    res = subprocess.run(
        [NODE, str(script)],
        input='null\n42\n{"id":"2","type":"ping"}\n',
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    records = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
    errors = [
        r for r in records if r.get("type") == "response" and r.get("success") is False
    ]
    assert len(errors) == 2, f"expected two error responses, got: {records}"
    assert all(r.get("id") is None for r in errors)
    assert any(
        r.get("type") == "response" and r.get("id") == "2" and r.get("success") is True
        for r in records
    ), f"sidecar died on the null line; records: {records}"


async def test_cancelled_request_cleans_up_and_late_response_is_dropped(
    tmp_path: Path,
) -> None:
    """Cancelling request() must not leave a dead future that a late response
    touches (InvalidStateError) nor break later requests."""
    _write_sidecar(
        tmp_path,
        """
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
            if (msg.type === "slow") {
              setTimeout(() => send({ type: "response", id: msg.id, success: true, data: {} }), 300);
              continue;
            }
            send({ type: "response", id: msg.id, success: true, data: { ok: true } });
          }
        });
        process.stdin.on("end", () => process.exit(0));
        send({ type: "ready", protocol: 2, node: process.version });
        """,
    )
    async with PiProcess(sidecar_dir=tmp_path) as proc:
        task = asyncio.create_task(proc.request("slow"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # give the late response time to arrive and be dropped by the reader
        await asyncio.sleep(0.4)
        assert proc._reader_task is not None
        assert not proc._reader_task.done()
        assert not proc._pending
        assert (await proc.request("ping", timeout=2.0))["ok"] is True


async def test_request_rejects_reserved_payload_keys() -> None:
    """A payload carrying id/type must not overwrite protocol fields."""
    proc = PiProcess()
    with pytest.raises(PiProcessError, match="reserved by the JSONL protocol"):
        await proc.request("echo", {"id": "5", "type": "evil"})
    with pytest.raises(PiProcessError, match="reserved by the JSONL protocol"):
        await proc.request("echo", {"id": "5"})
    with pytest.raises(PiProcessError, match="reserved by the JSONL protocol"):
        await proc.request("echo", {"type": "evil"})


@needs_node
async def test_detached_async_event_handler_is_tracked_and_cancelled_on_close(
    tmp_path: Path,
) -> None:
    """Async on_event tasks must stay strongly referenced and be cancelled by close()."""
    _write_sidecar(
        tmp_path,
        """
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
            send({ type: "event", kind: "test", id: msg.id });
            send({ type: "response", id: msg.id, success: true, data: { ok: true } });
          }
        });
        process.stdin.on("end", () => process.exit(0));
        send({ type: "ready", protocol: 1, node: process.version });
        """,
    )
    started = asyncio.Event()
    cancelled = False

    async def slow_handler(_: dict) -> None:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    proc = PiProcess(sidecar_dir=tmp_path)
    await proc.start()
    await proc.request("ping", on_event=slow_handler)
    await asyncio.wait_for(started.wait(), timeout=2.0)
    assert len(proc._bg_tasks) == 1
    await proc.close()
    assert cancelled
    assert not proc._bg_tasks


@needs_node
async def test_close_cancellation_still_kills_process_and_cleans_tasks(tmp_path: Path) -> None:
    """Cancelling close() while waiting on a stubborn sidecar must still kill and clean up."""
    _write_sidecar(
        tmp_path,
        """
        process.stdout.write(JSON.stringify({ type: "ready", protocol: 1, node: process.version }) + "\\n");
        process.stdin.resume();
        setInterval(() => {}, 1000);
        """,
    )
    proc = PiProcess(sidecar_dir=tmp_path)
    await proc.start()
    assert proc._proc is not None
    raw_proc = proc._proc
    close_task = asyncio.create_task(proc.close(timeout=10.0))
    await asyncio.sleep(0.05)
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    assert not proc.alive
    assert proc._proc is None
    await asyncio.wait_for(raw_proc.wait(), timeout=3.0)


@needs_node
async def test_send_awaits_stdin_drain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """request() must await proc.stdin.drain() so large payloads apply backpressure."""
    _write_sidecar(
        tmp_path,
        """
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
            send({ type: "response", id: msg.id, success: true, data: { ok: true } });
          }
        });
        process.stdin.on("end", () => process.exit(0));
        send({ type: "ready", protocol: 1, node: process.version });
        """,
    )
    async with PiProcess(sidecar_dir=tmp_path) as proc:
        assert proc._proc is not None
        assert proc._proc.stdin is not None
        drained = 0
        real_drain = proc._proc.stdin.drain

        async def spy_drain() -> None:
            nonlocal drained
            drained += 1
            await real_drain()

        monkeypatch.setattr(proc._proc.stdin, "drain", spy_drain)
        assert (await proc.request("ping"))["ok"] is True
        assert drained == 1


def test_ensure_sidecar_refuses_to_delete_a_foreign_override_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PI2PY_SIDECAR_DIR", str(tmp_path))
    (tmp_path / "not-ours.txt").write_text("user data\n", encoding="utf-8")

    def lose_rename_race(src: Path, dst: Path) -> None:
        raise OSError("lost the rename race")

    monkeypatch.setattr("pi2py._install._run_npm_ci", lambda _: None)
    monkeypatch.setattr(Path, "rename", lose_rename_race)
    with pytest.raises(SidecarInstallError, match="refusing to replace"):
        ensure_sidecar()
    assert (tmp_path / "not-ours.txt").read_text(encoding="utf-8") == "user data\n"


# --- McpServer, usage, audit, render ---------------------------------------


def test_mcp_server_validates_at_construction_and_preserves_empty_env() -> None:
    with pytest.raises(ValueError, match="McpServer needs exactly one of"):
        McpServer()
    with pytest.raises(ValueError, match="McpServer needs exactly one of"):
        McpServer(command="x", url="http://example.com")

    srv = McpServer(command="python", args=["-V"], env={}, tool_timeout=1800)
    assert srv.payload() == {
        "command": "python",
        "args": ["-V"],
        "env": {},
        "toolTimeoutSeconds": 1800,
    }
    with pytest.raises(ValueError, match="tool_timeout"):
        McpServer(command="x", tool_timeout=0)


def test_usage_sums_messages_and_skips_non_numeric() -> None:
    messages = [
        {"usage": {"input": 10, "output": 5, "cached": True, "cost": {"total": 1.0}}},
        {"usage": {"input": 20, "output": 7, "cached": False}},
    ]
    usage = Usage.from_messages(messages)
    assert usage is not None
    assert usage.input_tokens == 30
    assert usage.output_tokens == 12
    assert usage.total_tokens == 42
    assert usage.cost == 1.0
    assert Reply("x").usage == Usage()


async def test_audit_log_sanitizes_name_and_avoids_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StubProcess:
        async def request(self, command: str, payload: dict, **kwargs: object) -> dict:
            return {"content": payload["input"], "messages": []}

    agent = Agent(
        model="m",
        provider={"id": "p", "baseUrl": "http://localhost:9"},
        name="../evil/agent name",
        audit_dir=tmp_path,
    )
    monkeypatch.setattr(agent, "_process", StubProcess())
    await agent.prompt("one")
    await agent.prompt("two")
    # Files must stay directly inside tmp_path (no directory traversal) and not overwrite.
    assert await asyncio.to_thread(_audit_files, tmp_path) == {"one", "two"}


async def test_print_response_stops_live_on_stream_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    stopped: list[bool] = []
    orig_stop = RunPrinter.close if hasattr(RunPrinter, "close") else None

    async def failing() -> AsyncIterator[AgentEvent]:
        yield AgentEvent(
            type="message_start",
            raw={"type": "message_start", "message": {"role": "assistant"}},
        )
        yield AgentEvent(
            type="message_update",
            raw={
                "type": "message_update",
                "assistantMessageEvent": {"type": "thinking_delta", "delta": "hmm"},
            },
        )
        raise RuntimeError("stream died mid-flight")

    def unfinished(_: EventStream) -> Reply:
        raise AssertionError("not reached")

    from rich.live import Live

    real_live_stop = Live.stop

    def spy_stop(self: Live) -> None:
        stopped.append(True)
        real_live_stop(self)

    monkeypatch.setattr(Live, "stop", spy_stop)

    import io

    buf = io.StringIO()
    console = Console(file=buf, width=80, force_terminal=True)
    with pytest.raises(RuntimeError, match="stream died mid-flight"):
        await EventStream(failing(), unfinished).print(console=console)
    assert stopped, "Live.stop() was not called when stream raised mid-flight"
    _ = orig_stop


# --- node discovery & sidecar install --------------------------------------


def test_node_candidates_sort_nvm_versions_by_semver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PI2PY_NODE", raising=False)
    monkeypatch.setattr("pi2py._node.shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    nvm = tmp_path / ".nvm" / "versions" / "node"
    for ver in ("v22.9.0", "v22.20.0", "v24.9.0", "v24.13.1"):
        binary = nvm / ver / "bin" / "node"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)

    found = [p for p in _candidates() if str(nvm) in p]
    versions = [Path(p).parent.parent.name for p in found]
    assert versions == ["v24.13.1", "v24.9.0", "v22.20.0", "v22.9.0"]


def test_ensure_sidecar_updates_stale_script_when_override_dir_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PI2PY_SIDECAR_DIR", str(tmp_path))
    (tmp_path / "sidecar.mjs").write_text("// stale script\n", encoding="utf-8")
    (tmp_path / "package.json").write_bytes(
        (
            Path(__file__).resolve().parent.parent / "src" / "pi2py" / "node" / "package.json"
        ).read_bytes()
    )
    (tmp_path / "package-lock.json").write_bytes(
        (
            Path(__file__).resolve().parent.parent / "src" / "pi2py" / "node" / "package-lock.json"
        ).read_bytes()
    )
    (tmp_path / ".complete").write_text("ok\n", encoding="utf-8")

    npm_called = False

    def fake_npm(directory: Path) -> None:
        nonlocal npm_called
        npm_called = True

    monkeypatch.setattr("pi2py._install._run_npm_ci", fake_npm)
    result_dir = ensure_sidecar()
    assert result_dir == tmp_path
    # Same lockfile means no expensive npm ci needed, yet stale sidecar.mjs is refreshed.
    assert not npm_called
    assert "// stale script" not in (tmp_path / "sidecar.mjs").read_text(encoding="utf-8")


def test_agent_thinking_level_forwarded_and_validated() -> None:
    agent = Agent(model="m", provider={"id": "p", "baseUrl": "http://localhost:9"}, thinking_level="high")
    assert agent._payload["thinkingLevel"] == "high"

    default_agent = Agent(model="m", provider={"id": "p", "baseUrl": "http://localhost:9"})
    assert "thinkingLevel" not in default_agent._payload

    bad: object = "turbo"
    with pytest.raises(ValueError, match="invalid thinking_level"):
        Agent(model="m", provider={"id": "p", "baseUrl": "http://localhost:9"}, thinking_level=bad)  # ty: ignore[invalid-argument-type]
