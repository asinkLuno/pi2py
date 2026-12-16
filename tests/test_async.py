"""Async transport + agent facade tests.

Transport tests run the real sidecar (same fixture setup as
test_transport.py). Agent facade tests use a fake
:class:`~pi2py.async_transport.AsyncPiProcess` and only check the payload
plumbing added with resident sessions, run timeouts, and MCP tool prefixes —
the live-provider behavior is covered by the sync twin's tests.
"""

import asyncio
import os
import shutil
import time
from typing import Any

import pytest

from pi2py import (
    AsyncPiProcess,
    SidecarTimeout,
)
lazy from pi2py.async_transport import _kill_async_at_exit, shared_async_process

pytestmark_transport = pytest.mark.skipif(
    shutil.which("node") is None and os.environ.get("PI2PY_NODE") is None,
    reason="Node.js not available",
)


# ---------------------------------------------------------------------------
# Transport (real sidecar)


@pytest.mark.parametrize(
    ("command", "payload", "check"),
    [
        ("ping", {}, lambda d: d["pong"] is True),
        ("echo", {"payload": {"a": [1, 2, 3]}}, lambda d: d["echo"] == {"a": [1, 2, 3]}),
        ("sleep", {"ms": 30}, lambda d: d["slept"] == 30),
    ],
)
def test_async_roundtrip(
    command: str,
    payload: dict,
    check: Any,
) -> None:
    async def main() -> None:
        async with AsyncPiProcess() as process:
            assert check(await process.request(command, payload))

    asyncio.run(main())


def test_async_timeout_recovers() -> None:
    """A timed-out sleep is aborted out-of-band; the protocol survives."""

    async def main() -> None:
        async with AsyncPiProcess() as process:
            with pytest.raises(SidecarTimeout):
                await process.request("sleep", {"ms": 4000}, timeout=0.5)
            # the abort must not poison later requests on the same process
            assert (await process.request("ping"))["pong"] is True

    asyncio.run(main())


def test_async_concurrent_sleeps() -> None:
    async def main() -> None:
        async with AsyncPiProcess() as process:
            started = time.monotonic()
            await asyncio.gather(*(process.request("sleep", {"ms": 400}) for _ in range(3)))
            elapsed = time.monotonic() - started
            # 3×400ms serial would be ~1.2s; concurrent should stay well under
            assert elapsed < 1.0, f"concurrent sleeps took {elapsed:.2f}s"

    asyncio.run(main())


def test_async_event_forwarding() -> None:
    async def main() -> None:
        events: list[dict] = []
        async with AsyncPiProcess(on_event=events.append) as process:
            data = await process.request("emit-test-event", {"n": 7})
            assert data["emitted"] is True
            assert events[0]["n"] == 7

    asyncio.run(main())


def test_async_close_kills_process() -> None:
    async def main() -> None:
        process = AsyncPiProcess()
        await process.start()
        assert process.alive
        await process.close()
        assert not process.alive

    asyncio.run(main())


def test_shared_async_process_is_one_per_loop_and_replaces_a_dead_one() -> None:
    async def main() -> AsyncPiProcess:
        first = await shared_async_process()
        assert await shared_async_process() is first
        first.kill_hard()
        revived = await shared_async_process()
        assert revived is not first
        assert revived.alive
        return revived

    revived = asyncio.run(main())
    assert not revived.alive  # the loop's shutdown took its sidecar with it

    async def main2() -> AsyncPiProcess:
        return await shared_async_process()

    fresh = asyncio.run(main2())
    assert fresh is not revived


def test_async_atexit_hook_kills_live_processes() -> None:
    process = AsyncPiProcess()
    loop = asyncio.new_event_loop()
    loop.run_until_complete(process.start())
    loop.close()  # not asyncio.run: no task cancellation, the sidecar stays up
    assert process.alive
    assert process._proc is not None
    pid = process._proc.pid

    _kill_async_at_exit()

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
