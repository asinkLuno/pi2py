"""The asyncio transport to the pi2py Node sidecar: process lifecycle + JSONL protocol.

This is the low-level building block; the :class:`pi2py.Agent` facade is built on
top of it. Protocol rules (mirroring pi's own RPC mode):

- stdin/stdout carry JSONL records; stdout is protocol-only, diagnostics
  go to stderr (kept in ``stderr_tail`` for error reports)
- requests carry a string ``id``; responses echo it and may arrive out of
  order — always correlate by id
- the ``on_record`` constructor callback taps every record in both
  directions — ``on_record("tx" | "rx", record)`` — e.g. to mirror traffic
  to a log or MLflow
- ``event`` records are dispatched from the reader task: records echoing a
  pending request's ``id`` go to that request's ``on_event`` callback
  (see :meth:`PiProcess.request`), the rest to the ``on_event`` constructor
  callback; both may be plain functions or coroutines
- ``tool_call`` records are the sidecar asking *this* process to run an
  agent's inline tool (see :meth:`PiProcess.bind_tools`); the answer is a
  ``response`` record echoing the call id
- closing stdin (``close()``) asks the sidecar to exit gracefully; a
  ``timeout`` sends an out-of-band ``abort`` for that request's id
"""

import asyncio
import atexit
import contextlib
import json
import logging
import os
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import Protocol, Self

from pi2py._install import ensure_sidecar
from pi2py._node import find_node
from pi2py.errors import Pi2pyError
lazy from pi2py.tools import Toolset

Record = dict[str, object]
EventHandler = Callable[[Record], object]
"""Receives one ``event`` record; may return an awaitable, which runs in the background."""
RecordHandler = Callable[[str, Record], object]

_STARTUP_TIMEOUT = 15.0
_CLOSE_TIMEOUT = 5.0
_STDERR_DRAIN_TIMEOUT = 1.0
_PROTOCOL = 2


async def _iter_lines(stream: asyncio.StreamReader) -> AsyncIterator[bytes]:
    """Yield lines of any length without StreamReader's per-line limit."""
    buffer = bytearray()
    while chunk := await stream.read(65536):
        buffer.extend(chunk)
        while (i := buffer.find(b"\n")) != -1:
            yield bytes(buffer[:i])
            del buffer[: i + 1]
    if buffer:
        yield bytes(buffer)


class PiProcessError(Pi2pyError):
    """The sidecar process failed, died, or was misused."""

    retryable: bool = True


class SidecarCommandError(PiProcessError):
    """The sidecar rejected a command or reported a command-level error."""

    retryable: bool = False


class SidecarTimeout(PiProcessError):  # noqa: N818
    """A command did not receive its response within the timeout."""

    retryable: bool = True


class ProcessHandle(Protocol):
    """What :class:`pi2py.agent.Agent` needs from an injected
    process. :class:`PiProcess` satisfies this structurally.
    """

    async def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,  # noqa: ASYNC109
        on_event: EventHandler | None = None,
    ) -> Record: ...

    async def close(self) -> None: ...

    def bind_tools(self, scope: str, tools: Toolset) -> None: ...

    """Route ``tool_call`` records carrying ``scope`` to ``tools`` (see :mod:`pi2py.tools`)."""


class _Pending:
    __slots__ = ("future", "on_event")

    def __init__(self, future: asyncio.Future[Record], on_event: EventHandler | None):
        self.future = future
        self.on_event = on_event


class PiProcess:
    """A running pi2py Node sidecar process, driven by asyncio.

    Usage::

        async with PiProcess(on_event=print) as proc:
            data = await proc.request("ping")

    All methods are coroutines except :meth:`kill_hard` and must run in the
    same event loop that started the process. A loop that exits without
    :meth:`close` leaves the sidecar running; the interpreter-exit hook then
    kills it best-effort.
    """

    def __init__(
        self,
        *,
        node_path: str | None = None,
        sidecar_dir: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        on_event: EventHandler | None = None,
        on_record: RecordHandler | None = None,
        startup_timeout: float = _STARTUP_TIMEOUT,
    ) -> None:
        self._node_path = node_path
        self._sidecar_dir = Path(sidecar_dir) if sidecar_dir is not None else None
        self._env: dict[str, str] | None = dict(env) if env is not None else None
        self._on_event = on_event
        self._on_record = on_record
        self._startup_timeout = startup_timeout

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[object]] = set()
        self._write_lock = asyncio.Lock()
        self._pending: dict[str, _Pending] = {}
        # scope -> Toolset, held weakly: the agent that owns the tools keeps them alive
        self._tool_scopes: weakref.WeakValueDictionary[str, Toolset] = weakref.WeakValueDictionary()
        self._timed_out_ids: deque[str] = deque(maxlen=256)
        self._next_id = 0
        self._started = asyncio.Event()
        self._node_version: str | None = None
        self._protocol: int | None = None
        self._fatal: str | None = None
        self._closing = False
        self._dead = False
        self._exit_code: int | None = None
        self._stderr_lines: deque[str] = deque(maxlen=200)

    # -- lifecycle ----------------------------------------------------------

    @property
    def node_version(self) -> str | None:
        """Node version reported by the sidecar, e.g. ``'v24.13.1'``."""
        return self._node_version

    @property
    def exit_code(self) -> int | None:
        """Sidecar exit code once it has terminated, else ``None``."""
        return self._exit_code

    @property
    def alive(self) -> bool:
        return self._proc is not None and not self._dead

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)

    async def start(self) -> None:
        """Spawn the sidecar and wait for its ``ready`` record."""
        if self._proc is not None:
            raise PiProcessError("PiProcess already started")
        # cwd is sidecar_dir, so relative paths would resolve against it:
        # anchor node, dir and script to the caller's directory first.
        node = self._node_path or await asyncio.to_thread(find_node)
        if os.sep in node:
            node = await asyncio.to_thread(os.path.abspath, node)
        sidecar_dir = (self._sidecar_dir or await asyncio.to_thread(ensure_sidecar)).resolve()
        script = sidecar_dir / "sidecar.mjs"
        if not script.is_file():
            raise PiProcessError(f"sidecar script not found: {script}")
        self._closing = False
        self._dead = False
        self._fatal = None
        self._exit_code = None
        self._started.clear()
        env = self._env if self._env is not None else os.environ.copy()
        # cwd anchors relative MCP server paths; NODE_PATH stays whatever
        # the caller set — node_modules lives inside sidecar_dir.
        proc = await asyncio.create_subprocess_exec(
            node,
            str(script),
            cwd=str(sidecar_dir),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        self._proc = proc
        self._reader_task = asyncio.create_task(self._reader_loop(proc), name="pi2py-reader")
        self._stderr_task = asyncio.create_task(self._stderr_loop(proc), name="pi2py-stderr")
        _LIVE.add(self)
        try:
            await self._await_ready()
        except BaseException:
            await self.close()
            raise

    async def _await_ready(self) -> None:
        try:
            await asyncio.wait_for(self._started.wait(), self._startup_timeout)
        except TimeoutError:
            raise PiProcessError(
                f"sidecar did not report ready within {self._startup_timeout}s\n{self.stderr_tail}"
            ) from None
        failure = self._fatal or (self._death_message() if self._dead else None)
        if failure is None:
            if self._protocol == _PROTOCOL:
                return
            failure = f"protocol mismatch: got {self._protocol}, expected {_PROTOCOL}"
        raise PiProcessError(f"sidecar failed to start: {failure}")

    async def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,  # noqa: ASYNC109
        on_event: EventHandler | None = None,
    ) -> Record:
        """Send a command and await its id-matched response.

        ``on_event``, if given, receives this request's ``event`` records
        (records echoing its id); sync or async callables both work.

        Raises SidecarCommandError if the sidecar reports failure,
        SidecarTimeout on timeout, PiProcessError if the process is gone.
        """
        if payload:
            conflicts = {"id", "type"} & payload.keys()
            if conflicts:
                raise PiProcessError(
                    f"payload keys {sorted(conflicts)} are reserved by the JSONL protocol"
                )
        if self._proc is None:
            raise PiProcessError("PiProcess not started")
        pending, pid = self._register_pending(on_event)
        record: Record = {"id": pid, "type": command}
        if payload:
            record.update(payload)
        try:
            await self._send(record)
        except BaseException:
            self._pending.pop(pid, None)
            pending.future.cancel()
            raise
        try:
            result = await asyncio.wait_for(pending.future, timeout)
        except TimeoutError:
            self._abort_timed_out(pid)
            if self._dead:
                raise PiProcessError(self._death_message()) from None
            raise SidecarTimeout(f"no response for {command!r} within {timeout}s") from None
        except asyncio.CancelledError:
            # clean up exactly like the timeout path, then re-raise
            self._abort_timed_out(pid)
            raise
        return result or {}

    def bind_tools(self, scope: str, tools: Toolset) -> None:
        """Make ``tool_call`` records carrying ``scope`` run ``tools``'s functions here."""
        self._tool_scopes[scope] = tools

    async def _answer_tool_call(self, record: Record) -> None:
        """Run the requested tool and answer with a ``response`` echoing the call id."""
        reply: Record = {"type": "response", "id": record.get("id")}
        scope, name, args = record.get("scope"), record.get("name"), record.get("args")
        toolset = self._tool_scopes.get(scope) if isinstance(scope, str) else None
        fn = toolset.get(name) if toolset is not None else None
        if fn is None or toolset is None or not isinstance(name, str):
            reply["success"] = False
            reply["error"] = f"no tool {name!r} bound for scope {scope!r}"
        else:
            reply["success"] = True
            reply["data"] = await toolset.invoke(name, args if isinstance(args, dict) else {})
        if not self._closing and not self._dead:
            await self._send(reply)

    def _register_pending(self, on_event: EventHandler | None) -> tuple[_Pending, str]:
        if self._dead or self._closing:
            raise PiProcessError(self._death_message())
        pid = str(self._next_id)
        self._next_id += 1
        pending = _Pending(asyncio.get_running_loop().create_future(), on_event)
        self._pending[pid] = pending
        return pending, pid

    def _abort_timed_out(self, pid: str) -> None:
        self._pending.pop(pid, None)
        self._timed_out_ids.append(pid)
        if not self._dead and not self._closing:
            with contextlib.suppress(PiProcessError):
                self._write_nowait({"type": "abort", "id": pid})

    async def close(self, timeout: float = _CLOSE_TIMEOUT) -> None:  # noqa: ASYNC109
        """Ask the sidecar to exit (close stdin), then reap it. Idempotent."""
        proc = self._proc
        if proc is None:
            return
        self._closing = True
        if not self._dead and proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.close()
        try:
            try:
                await asyncio.wait_for(proc.wait(), timeout)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
            for task in (self._reader_task, self._stderr_task, *list(self._bg_tasks)):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            for task in (self._reader_task, self._stderr_task, *list(self._bg_tasks)):
                if task is not None and not task.done():
                    task.cancel()
            self._bg_tasks.clear()
            self._proc = None
            _LIVE.discard(self)

    def kill_hard(self) -> None:
        """Synchronously kill the sidecar (emergency path, e.g. at interpreter
        exit). Unlike :meth:`close` it cannot wait for the sidecar or drain
        its reader tasks."""
        proc = self._proc
        if proc is None:
            return
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        for task in (self._reader_task, self._stderr_task, *list(self._bg_tasks)):
            # a task on a closed loop can never run again; cancelling it would
            # only leave it half-cancelled
            if task is not None and not task.get_loop().is_closed():
                task.cancel()
        self._bg_tasks.clear()
        self._proc = None
        _LIVE.discard(self)

    async def __aenter__(self) -> Self:
        if self._proc is None:
            await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    # -- internals ----------------------------------------------------------

    def _write_nowait(self, record: Record) -> asyncio.StreamWriter:
        proc = self._proc
        if self._closing or self._dead or proc is None or proc.stdin is None:
            raise PiProcessError(self._death_message())
        data = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        try:
            proc.stdin.write(data)
        except (BrokenPipeError, ConnectionResetError, OSError, ValueError) as exc:
            raise PiProcessError(self._death_message()) from exc
        # tapped synchronously from the loop thread (request/close), so a
        # slow callback only delays its own caller
        self._tap("tx", record)
        return proc.stdin

    async def _send(self, record: Record) -> None:
        async with self._write_lock:
            stdin = self._write_nowait(record)
            try:
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError, ValueError) as exc:
                raise PiProcessError(self._death_message()) from exc

    async def _reader_loop(self, proc: asyncio.subprocess.Process) -> None:
        loop = asyncio.get_running_loop()
        assert proc.stdout is not None
        # Read raw chunks instead of StreamReader.readline: the default 64 KiB
        # line limit breaks on large tool results (e.g. a whole glossary).
        try:
            async for line in _iter_lines(proc.stdout):
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    record = json.loads(text)
                except json.JSONDecodeError:
                    self._stderr_lines.append(f"[pi2py] non-JSON stdout line: {text[:200]}")
                    continue
                self._tap("rx", record)
                self._dispatch(record)
        except asyncio.CancelledError:
            # nobody is left to read the protocol, so the sidecar is unusable:
            # take it down rather than wait (forever) for it to exit
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            raise
        finally:
            # A coroutine abandoned without close() (loop closed or dropped
            # unreferenced) is finalized by gc: GeneratorExit is in flight and
            # awaiting is impossible. The atexit hook reaps the sidecar then.
            if loop.is_running():
                await self._on_death(proc)

    async def _stderr_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        async for line in _iter_lines(proc.stderr):
            self._stderr_lines.append(line.decode("utf-8", errors="replace").rstrip("\n"))

    def _dispatch(self, record: Record) -> None:
        rtype = record.get("type")
        if rtype == "response":
            self._handle_response(record)
        elif rtype == "event":
            self._handle_event(record)
        elif rtype == "ready":
            protocol = record.get("protocol")
            self._protocol = protocol if isinstance(protocol, int) else None
            node = record.get("node")
            self._node_version = node if isinstance(node, str) else None
            self._started.set()
        elif rtype == "tool_call":
            self._detach(self._answer_tool_call(record))
        elif rtype == "fatal":
            self._fatal = str(record.get("message", "unknown fatal error"))
            self._started.set()
        else:
            self._stderr_lines.append(f"[pi2py] unknown record type: {rtype!r}")

    def _handle_response(self, record: Record) -> None:
        rid = record.get("id")
        pending = self._pending.pop(rid, None) if isinstance(rid, str) else None
        if pending is None:
            if not (isinstance(rid, str) and rid in self._timed_out_ids):
                self._stderr_lines.append(
                    "[pi2py] stray response: " + json.dumps(record, ensure_ascii=False)[:200]
                )
            return
        if pending.future.done():
            # the waiter timed out or was cancelled between the future being
            # cancelled and this response arriving — touching it again would
            # raise InvalidStateError inside the reader task
            return
        if record.get("success"):
            data = record.get("data")
            pending.future.set_result(data if isinstance(data, dict) else {})
        else:
            pending.future.set_exception(
                SidecarCommandError(str(record.get("error", "command failed")))
            )

    def _handle_event(self, record: Record) -> None:
        handler = self._event_handler_for(record)
        if handler is None:
            return
        try:
            result = handler(record)
        except Exception as exc:  # noqa: BLE001 — user callbacks must not kill the reader task
            self._stderr_lines.append(f"[pi2py] on_event raised: {exc!r}")
            return
        self._detach(result)

    def _tap(self, direction: str, record: Record) -> None:
        if self._on_record is None:
            return
        try:
            result = self._on_record(direction, record)
        except Exception as exc:  # noqa: BLE001 — user callbacks must not kill transport tasks
            self._stderr_lines.append(f"[pi2py] on_record raised: {exc!r}")
            return
        self._detach(result)

    def _detach(self, result: object) -> None:
        """Run a sync-or-async callback's awaitable in the background.

        The reader task must keep draining stdout while a slow async handler
        runs, so the handler's task is tracked in ``_bg_tasks`` (preventing
        premature GC and allowing ``close()`` to cancel it) with a failure logger.
        """
        if asyncio.iscoroutine(result):
            task: asyncio.Task[object] = asyncio.get_running_loop().create_task(result)
            self._bg_tasks.add(task)
            task.add_done_callback(self._on_bg_task_done)
        elif isinstance(result, asyncio.Future):
            result.add_done_callback(_log_task_failure)

    def _on_bg_task_done(self, task: asyncio.Task[object]) -> None:
        self._bg_tasks.discard(task)
        _log_task_failure(task)

    def _event_handler_for(self, record: Record) -> EventHandler | None:
        """An event echoing a pending request's id belongs to that request."""
        rid = record.get("id")
        if isinstance(rid, str):
            pending = self._pending.get(rid)
            if pending is not None and pending.on_event is not None:
                return pending.on_event
            if rid in self._timed_out_ids:
                return None
        return self._on_event

    async def _on_death(self, proc: asyncio.subprocess.Process) -> None:
        code = await proc.wait()
        if self._dead:
            return
        stderr_task = self._stderr_task
        if stderr_task is not None and not stderr_task.done():
            # Boundedly wait for the stderr drain so the death message carries
            # the full tail. Shielded: close() cancels the reader (this task)
            # before the stderr task, and that cancellation must not kill the
            # drain — nor may this wait outlive its bound.
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(stderr_task), _STDERR_DRAIN_TIMEOUT)
        self._dead = True
        self._exit_code = code
        pending = list(self._pending.items())
        self._pending.clear()
        self._started.set()
        for _, p in pending:
            if not p.future.done():
                p.future.set_exception(PiProcessError(self._death_message()))

    def _death_message(self) -> str:
        code = self._exit_code if self._exit_code is not None else "unknown"
        tail = self.stderr_tail
        msg = f"sidecar exited (code {code})"
        if tail:
            msg += f"\n{tail}"
        return msg


def _log_task_failure(task: asyncio.Future) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        log.warning("async on_event/on_record failed: %r", exc)


log = logging.getLogger(__name__)

_LIVE: weakref.WeakSet[PiProcess] = weakref.WeakSet()


def _kill_at_exit() -> None:
    # The event loop is gone by now, so graceful close() is impossible —
    # best effort: kill and let the OS reap.
    for process in list(_LIVE):
        process.kill_hard()


atexit.register(_kill_at_exit)


_SidecarKey = tuple[str | None, str | None]
"""(node_path, sidecar_dir) as given; agents configured alike share one process."""

_shared_by_loop: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[_SidecarKey, PiProcess]
] = weakref.WeakKeyDictionary()
_shared_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


async def shared_process(
    node_path: str | None = None, sidecar_dir: str | Path | None = None
) -> PiProcess:
    """The sidecar for :class:`pi2py.Agent`\\ s on the running event loop that ask for the
    same ``node_path`` / ``sidecar_dir``, started on first use. It dies with the loop; a
    crashed one is replaced on the next call."""
    loop = asyncio.get_running_loop()
    key = (node_path, None if sidecar_dir is None else str(sidecar_dir))
    processes = _shared_by_loop.setdefault(loop, {})
    process = processes.get(key)
    if process is not None and process.alive:
        return process
    lock = _shared_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _shared_locks[loop] = lock
    async with lock:
        # double-check: a concurrent caller may have started it meanwhile
        process = processes.get(key)
        if process is not None and process.alive:
            return process
        if process is not None:
            await process.close()
        process = PiProcess(node_path=node_path, sidecar_dir=sidecar_dir)
        await process.start()
        processes[key] = process
    return process
