"""Sync transport to the pi2py Node sidecar: process lifecycle + JSONL protocol.

This is the low-level building block; the agno-style Agent facade is built on
top of it. Protocol rules (mirroring pi's own RPC mode):

- stdin/stdout carry JSONL records; stdout is protocol-only, diagnostics
  go to stderr (kept in ``stderr_tail`` for error reports)
- requests carry a string ``id``; responses echo it and may arrive out of
  order — always correlate by id
- the ``on_record`` constructor callback taps every record in both
  directions — ``on_record("tx" | "rx", record)`` — e.g. to mirror traffic
  to a log or MLflow
- ``event`` records are dispatched from the reader thread: records echoing a
  pending request's ``id`` go to that request's ``on_event`` callback
  (see :meth:`request`), the rest to the ``on_event`` constructor callback
- closing stdin (``close()``) asks the sidecar to exit gracefully
"""

import atexit
import contextlib
import json
import os
import subprocess
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, Self

from pi2py._install import ensure_sidecar
from pi2py._node import find_node

Record = dict[str, object]
EventHandler = Callable[[Record], None]
RecordHandler = Callable[[str, Record], None]


class ProcessHandle(Protocol):
    """What :class:`pi2py.agent.Agent` needs from an injected process.

    :class:`PiProcess` satisfies this structurally; tests may substitute any
    stub with the same ``request``/``close`` shape.
    """

    def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,
        on_event: EventHandler | None = None,
    ) -> Record: ...

    def close(self) -> None: ...


_STARTUP_TIMEOUT = 15.0
_CLOSE_TIMEOUT = 5.0
_PROTOCOL = 1


class PiProcessError(Exception):
    """The sidecar process failed, died, or was misused."""


class SidecarCommandError(PiProcessError):
    """The sidecar rejected a command or reported a command-level error."""


class SidecarTimeout(PiProcessError):  # noqa: N818
    """A command did not receive its response within the timeout."""


class _Pending:
    __slots__ = ("error", "event", "on_event", "result")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Record | None = None
        self.error: PiProcessError | None = None
        self.on_event: EventHandler | None = None


def _terminate_proc(proc: subprocess.Popen[bytes], timeout: float) -> None:
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class PiProcess:
    """A running pi2py Node sidecar process.

    Usage::

        with PiProcess(on_event=print) as proc:
            data = proc.request("ping")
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

        self._proc: subprocess.Popen[bytes] | None = None
        self._threads: list[threading.Thread] = []
        self._pending_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._timed_out_ids: deque[str] = deque(maxlen=256)
        self._next_id = 0
        self._init_event = threading.Event()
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

    def start(self) -> None:
        """Spawn the sidecar and wait for its ``ready`` record."""
        if self._proc is not None:
            raise PiProcessError("PiProcess already started")
        node = self._node_path or find_node()
        sidecar_dir = self._sidecar_dir or ensure_sidecar()
        script = sidecar_dir / "sidecar.mjs"
        if not script.is_file():
            raise PiProcessError(f"sidecar script not found: {script}")
        self._closing = False
        self._dead = False
        self._fatal = None
        self._exit_code = None
        self._init_event.clear()
        proc = subprocess.Popen(
            [node, str(script)],
            cwd=str(sidecar_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._env if self._env is not None else os.environ.copy(),
        )
        self._proc = proc
        self._threads = [
            threading.Thread(
                target=self._reader_loop, args=(proc,), name="pi2py-reader", daemon=True
            ),
            threading.Thread(
                target=self._stderr_loop, args=(proc,), name="pi2py-stderr", daemon=True
            ),
        ]
        for t in self._threads:
            t.start()
        _LIVE.add(self)
        self._await_ready()

    def _await_ready(self) -> None:
        if not self._init_event.wait(self._startup_timeout):
            self._kill_hard()
            raise PiProcessError(
                f"sidecar did not report ready within {self._startup_timeout}s\n{self.stderr_tail}"
            )
        if self._fatal is not None:
            self._kill_hard()
            raise PiProcessError(f"sidecar failed to start: {self._fatal}")
        if self._dead:
            self._kill_hard()
            raise PiProcessError(f"sidecar failed to start: {self._death_message()}")
        if self._protocol != _PROTOCOL:
            self._kill_hard()
            raise PiProcessError(
                f"sidecar protocol mismatch: got {self._protocol}, expected {_PROTOCOL}"
            )

    def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,
        on_event: EventHandler | None = None,
    ) -> Record:
        """Send a command and block until its id-matched response arrives.

        ``on_event``, if given, receives this request's ``event`` records
        (records echoing its id) from the reader thread while the call blocks.

        Raises SidecarCommandError if the sidecar reports failure,
        SidecarTimeout on timeout, PiProcessError if the process is gone.
        """
        if self._proc is None:
            raise PiProcessError("PiProcess not started")
        pid, pending = self._register_pending(on_event)
        record: Record = {"id": pid, "type": command}
        if payload:
            record.update(payload)
        try:
            self._send(record)
        except PiProcessError:
            with self._pending_lock:
                self._pending.pop(pid, None)
            raise
        if not pending.event.wait(timeout):
            self._abort_timed_out(pid)
            if self._dead:
                raise PiProcessError(self._death_message()) from None
            raise SidecarTimeout(f"no response for {command!r} within {timeout}s")
        if pending.error is not None:
            raise pending.error
        return pending.result or {}

    def _register_pending(self, on_event: EventHandler | None) -> tuple[str, _Pending]:
        with self._pending_lock:
            if self._dead or self._closing:
                raise PiProcessError(self._death_message())
            pid = str(self._next_id)
            self._next_id += 1
            pending = _Pending()
            pending.on_event = on_event
            self._pending[pid] = pending
            return pid, pending

    def _abort_timed_out(self, pid: str) -> None:
        with self._pending_lock:
            self._pending.pop(pid, None)
            self._timed_out_ids.append(pid)
        if not self._dead and not self._closing:
            with contextlib.suppress(PiProcessError):
                self._send({"type": "abort", "id": pid})

    def close(self, timeout: float = _CLOSE_TIMEOUT) -> None:
        """Ask the sidecar to exit (close stdin), then reap it. Idempotent."""
        with self._write_lock:
            proc = self._proc
            if proc is None:
                return
            self._closing = True
            if not self._dead and proc.stdin is not None:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.close()
        if not self._dead:
            _terminate_proc(proc, timeout)
        for t in self._threads:
            t.join(timeout=2.0)
        self._proc = None
        _LIVE.discard(self)

    def __enter__(self) -> Self:
        if self._proc is None:
            self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals ----------------------------------------------------------

    def _send(self, record: Record) -> None:
        data = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        with self._write_lock:
            proc = self._proc
            if self._closing or self._dead or proc is None or proc.stdin is None:
                raise PiProcessError(self._death_message())
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise PiProcessError(self._death_message()) from exc
        # tapped outside the write lock so a slow callback can't block sends
        self._tap("tx", record)

    def _reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        # Binary readline splits on b"\n" only (never on U+2028/U+2029),
        # matching the sidecar's framing rules.
        out = proc.stdout
        while True:
            line = out.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError:
                self._stderr_lines.append(f"[pi2py] non-JSON stdout line: {text[:200]}")
                continue
            self._tap(
                "rx", record
            )  # before dispatch: response is tapped by the time request() returns
            self._dispatch(record)
        self._on_death(proc)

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
            self._init_event.set()
        elif rtype == "fatal":
            self._fatal = str(record.get("message", "unknown fatal error"))
            self._init_event.set()
        else:
            self._stderr_lines.append(f"[pi2py] unknown record type: {rtype!r}")

    def _handle_response(self, record: Record) -> None:
        rid = record.get("id")
        with self._pending_lock:
            pending = self._pending.pop(rid, None) if isinstance(rid, str) else None
            was_timed_out = isinstance(rid, str) and rid in self._timed_out_ids
        if pending is None:
            if not was_timed_out:
                self._stderr_lines.append(
                    "[pi2py] stray response: " + json.dumps(record, ensure_ascii=False)[:200]
                )
            return
        if record.get("success"):
            data = record.get("data")
            pending.result = data if isinstance(data, dict) else {}
        else:
            pending.error = SidecarCommandError(str(record.get("error", "command failed")))
        pending.event.set()

    def _handle_event(self, record: Record) -> None:
        handler = self._event_handler_for(record)
        if handler is None:
            return
        try:
            handler(record)
        except Exception as exc:  # noqa: BLE001 — user callbacks must not kill the reader thread
            self._stderr_lines.append(f"[pi2py] on_event raised: {exc!r}")

    def _tap(self, direction: str, record: Record) -> None:
        if self._on_record is None:
            return
        try:
            self._on_record(direction, record)
        except Exception as exc:  # noqa: BLE001 — user callbacks must not kill transport threads
            self._stderr_lines.append(f"[pi2py] on_record raised: {exc!r}")

    def _event_handler_for(self, record: Record) -> EventHandler | None:
        """An event echoing a pending request's id belongs to that request."""
        rid = record.get("id")
        if isinstance(rid, str):
            with self._pending_lock:
                pending = self._pending.get(rid)
                timed_out = rid in self._timed_out_ids
            if pending is not None and pending.on_event is not None:
                return pending.on_event
            if timed_out:
                return None
        return self._on_event

    def _stderr_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        for line in iter(proc.stderr.readline, b""):
            self._stderr_lines.append(line.decode("utf-8", errors="replace").rstrip("\n"))

    def _on_death(self, proc: subprocess.Popen[bytes]) -> None:
        code = proc.wait()
        with self._pending_lock:
            if self._dead:
                return
            self._dead = True
            self._exit_code = code
            pending = list(self._pending.items())
            self._pending.clear()
        self._init_event.set()
        for _, p in pending:
            p.error = PiProcessError(self._death_message())
            p.event.set()

    def _death_message(self) -> str:
        code = self._exit_code if self._exit_code is not None else "unknown"
        tail = self.stderr_tail
        msg = f"sidecar exited (code {code})"
        if tail:
            msg += f"\n{tail}"
        return msg

    def _kill_hard(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for t in self._threads:
            t.join(timeout=2.0)
        self._proc = None
        _LIVE.discard(self)


_LIVE: weakref.WeakSet[PiProcess] = weakref.WeakSet()
_shared_process: PiProcess | None = None  # strong ref: keeps the shared sidecar in _LIVE
_shared_lock = threading.Lock()


def shared_process() -> PiProcess:
    """The process-wide default sidecar, started on first use and reused by
    every :class:`pi2py.Agent` that does not inject its own ``process``.
    Closed at interpreter exit with every other live process."""
    global _shared_process
    with _shared_lock:
        if _shared_process is None or not _shared_process.alive:
            if _shared_process is not None:
                _shared_process.close()
            _shared_process = PiProcess()
            _shared_process.start()
        return _shared_process


def _close_at_exit() -> None:
    for process in list(_LIVE):
        try:
            process.close(timeout=1.0)
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup at interpreter exit
            print(f"pi2py: failed to close sidecar at exit: {exc!r}", file=sys.stderr)


atexit.register(_close_at_exit)
