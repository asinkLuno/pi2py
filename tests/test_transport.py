"""Transport tests against the real sidecar: request roundtrip, timeout abort,
concurrency, event forwarding, process lifetime, and the per-loop shared process."""

import asyncio
import shutil
import time
from pathlib import Path
from typing import Any
lazy from collections.abc import Callable

import pytest

from pi2py import PiProcess, SidecarTimeout
from pi2py.transport import _kill_at_exit, shared_process

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None,
    reason="Node.js not available",
)


@pytest.mark.parametrize(
    ("command", "payload", "check"),
    [
        ("ping", {}, lambda d: d["pong"] is True),
        ("echo", {"payload": {"a": [1, 2, 3]}}, lambda d: d["echo"] == {"a": [1, 2, 3]}),
        ("sleep", {"ms": 30}, lambda d: d["slept"] == 30),
    ],
)
async def test_roundtrip(
    command: str,
    payload: dict[str, Any],
    check: Callable[[dict[str, Any]], bool],
) -> None:
    async with PiProcess() as process:
        assert check(await process.request(command, payload))


async def test_timeout_recovers() -> None:
    """A timed-out sleep is aborted out-of-band; the protocol survives."""
    async with PiProcess() as process:
        with pytest.raises(SidecarTimeout):
            await process.request("sleep", {"ms": 4000}, timeout=0.5)
        # the abort must not poison later requests on the same process
        assert (await process.request("ping"))["pong"] is True


async def test_concurrent_sleeps() -> None:
    async with PiProcess() as process:
        started = time.monotonic()
        await asyncio.gather(*(process.request("sleep", {"ms": 400}) for _ in range(3)))
        elapsed = time.monotonic() - started
        # 3×400ms serial would be ~1.2s; concurrent should stay well under
        assert elapsed < 1.0, f"concurrent sleeps took {elapsed:.2f}s"


async def test_event_forwarding() -> None:
    events: list[dict[str, Any]] = []
    async with PiProcess(on_event=events.append) as process:
        data = await process.request("emit-test-event", {"n": 7})
        assert data["emitted"] is True
        assert events[0]["n"] == 7


async def test_large_record_does_not_break_reader() -> None:
    big = "x" * 200_000
    async with PiProcess() as process:
        data = await process.request("echo", {"payload": {"text": big}})
        assert data["echo"] == {"text": big}
        assert (await process.request("ping"))["pong"] is True


async def test_close_kills_process() -> None:
    process = PiProcess()
    await process.start()
    assert process.alive
    await process.close()
    assert not process.alive


async def test_shared_process_concurrent_callers_share_one_sidecar() -> None:
    """Two simultaneous first calls must not spawn two sidecars (leaking one)."""
    procs = await asyncio.gather(*(shared_process() for _ in range(4)))
    assert len({id(p) for p in procs}) == 1
    await procs[0].close()


def test_shared_process_is_one_per_loop_and_replaces_a_dead_one() -> None:
    async def main() -> PiProcess:
        first = await shared_process()
        assert await shared_process() is first
        first.kill_hard()
        revived = await shared_process()
        assert revived is not first
        assert revived.alive
        return revived

    revived = asyncio.run(main())
    assert not revived.alive  # the loop's shutdown took its sidecar with it

    async def main2() -> PiProcess:
        return await shared_process()

    fresh = asyncio.run(main2())
    assert fresh is not revived


async def test_shared_process_is_keyed_by_node_and_sidecar_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[tuple[str | None, Path | None]] = []

    class FakeProcess:
        alive = True

        def __init__(self, node_path: str | None = None, sidecar_dir: Path | None = None) -> None:
            created.append((node_path, sidecar_dir))

        async def start(self) -> None: ...

        async def close(self) -> None:
            self.alive = False

    monkeypatch.setattr("pi2py.transport.PiProcess", FakeProcess)
    default = await shared_process()
    assert await shared_process() is default
    pinned = await shared_process("/opt/node/bin/node", Path("/tmp/sidecar"))
    assert pinned is not default
    assert created == [(None, None), ("/opt/node/bin/node", Path("/tmp/sidecar"))]


# The loop is abandoned below, so asyncio's "task destroyed while pending" report
# for the reader tasks is expected: a closed loop can never finish them.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_atexit_hook_kills_live_processes() -> None:
    process = PiProcess()
    loop = asyncio.new_event_loop()
    loop.run_until_complete(process.start())
    loop.close()  # not asyncio.run: no task cancellation, the sidecar stays up
    assert process.alive
    assert process._proc is not None
    pid = process._proc.pid

    _kill_at_exit()

    assert not process.alive
    # unreaped until exit, so the best proof is that it is a zombie
    # SIGKILL takes a moment to land
    for _ in range(200):
        with open(f"/proc/{pid}/stat") as f:
            if f.read().split(")")[1].split()[0] == "Z":
                break
        time.sleep(0.05)
    else:
        raise AssertionError(f"sidecar {pid} still running")
