"""Run store: execution history as runs → attempts, plus content-addressed artifacts.

Runs and attempts are separate so a rerun never overwrites history: a rerun
either adds an attempt to the same run (retry) or creates a child run whose
upstream nodes are *copied* attempts pointing at the originals. Artifacts are
stored by sha256, so the same bytes are stored once however many attempts
produced them; large blobs live as files under ``blob_dir``.
"""

import hashlib
import json
import sqlite3
import threading
from collections.abc import Generator  # noqa: TC003 — the decorator needs it at runtime
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

__all__ = (
    "ArtifactRecord",
    "AttemptRecord",
    "RunRecord",
    "RunStore",
    "StoreError",
)

DEFAULT_BLOB_THRESHOLD = 1 << 20  # 1 MiB
RunStatus = Literal["running", "completed", "failed"]
AttemptStatus = Literal["running", "completed", "error", "copied"]

_ARTIFACT_SELECT = (
    "SELECT a.attempt_id, t.run_id, t.node_id, a.name, a.sha256, b.media_type, b.size"
    " FROM artifacts a JOIN attempts t ON t.id = a.attempt_id"
    " JOIN blobs b ON b.sha256 = a.sha256"
)


class StoreError(Exception):
    """A record the caller asked for does not exist."""


class _Locked:
    """A sqlite3 connection whose every call holds one lock, so any thread may use it."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        """Hold this to keep other threads off the connection, e.g. for a transaction."""
        return self._lock

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_db", "_lock"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._db, name, value)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._db, name)
        if not callable(attr):
            return attr

        def locked(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return locked


@dataclass(frozen=True)
class RunRecord:
    id: int
    graph: str
    status: RunStatus
    inputs: str
    output: str | None
    error: str | None
    parent_run_id: int | None
    from_node: str | None
    created_at: str
    finished_at: str | None

    @property
    def is_rerun(self) -> bool:
        return self.parent_run_id is not None


@dataclass(frozen=True)
class AttemptRecord:
    id: int
    run_id: int
    seq: int
    node_id: str
    status: AttemptStatus
    inputs: str
    state_before: str
    output: str | None
    error: str | None
    usage: str | None
    model: str | None
    started_at: str
    finished_at: str | None
    parent_attempt_id: int | None

    @property
    def is_copy(self) -> bool:
        return self.status == "copied"


@dataclass(frozen=True)
class ArtifactRecord:
    attempt_id: int
    run_id: int
    node_id: str
    name: str
    sha256: str
    media_type: str
    size: int


_RUN_COLS = (
    "id, graph, status, inputs, output, error, parent_run_id, from_node, created_at, finished_at"
)
_ATTEMPT_COLS = (
    "id, run_id, seq, node_id, status, inputs, state_before, output, error, usage, model, "
    "started_at, finished_at, parent_attempt_id"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY,
    graph         TEXT NOT NULL,
    status        TEXT NOT NULL,
    inputs        TEXT NOT NULL,
    output        TEXT,
    error         TEXT,
    parent_run_id INTEGER REFERENCES runs(id),
    from_node     TEXT,
    created_at    TEXT NOT NULL,
    finished_at   TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
    id                INTEGER PRIMARY KEY,
    run_id            INTEGER NOT NULL REFERENCES runs(id),
    seq               INTEGER NOT NULL,
    node_id           TEXT NOT NULL,
    status            TEXT NOT NULL,
    inputs            TEXT NOT NULL,
    state_before      TEXT NOT NULL,
    output            TEXT,
    error             TEXT,
    usage             TEXT,
    model             TEXT,
    started_at        TEXT NOT NULL,
    finished_at       TEXT,
    parent_attempt_id INTEGER REFERENCES attempts(id),
    UNIQUE (run_id, seq)
);
CREATE TABLE IF NOT EXISTS blobs (
    sha256     TEXT PRIMARY KEY,
    media_type TEXT NOT NULL,
    size       INTEGER NOT NULL,
    content    BLOB,
    path       TEXT
);
CREATE TABLE IF NOT EXISTS artifacts (
    attempt_id INTEGER NOT NULL REFERENCES attempts(id),
    name       TEXT NOT NULL,
    sha256     TEXT NOT NULL REFERENCES blobs(sha256),
    PRIMARY KEY (attempt_id, name)
);
CREATE INDEX IF NOT EXISTS attempts_run ON attempts(run_id, seq);
CREATE INDEX IF NOT EXISTS artifacts_sha ON artifacts(sha256);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def dumps(value: Any) -> str:
    """JSON text for a column; pydantic models and dataclasses are dumped by value."""
    from pydantic import TypeAdapter

    return json.dumps(TypeAdapter(Any).dump_python(value, mode="json"), ensure_ascii=False)


def loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


class RunStore:
    """SQLite-backed store; one connection, every mutation commits on its own."""

    def __init__(
        self,
        path: str | Path,
        *,
        blob_dir: str | Path | None = None,
        blob_threshold: int = DEFAULT_BLOB_THRESHOLD,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.blob_dir = Path(blob_dir) if blob_dir else self.path.with_suffix(".blobs")
        self.blob_threshold = blob_threshold
        # autocommit; one connection shared by the run thread and the UI server thread
        self._db = _Locked(
            sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    # -- lifecycle --------------------------------------------------------------

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Generator[None]:
        """A write transaction: re-entrant within a thread, and other threads
        wait for it to end (one connection, one lock) — a crash mid-node leaves
        the store consistent."""
        with self._db.lock:
            if self._db.in_transaction:
                yield
                return
            self._db.execute("BEGIN")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # -- runs -------------------------------------------------------------------

    def create_run(
        self,
        graph: str,
        inputs: Any,
        *,
        parent_run_id: int | None = None,
        from_node: str | None = None,
    ) -> int:
        cur = self._db.execute(
            "INSERT INTO runs (graph, status, inputs, parent_run_id, from_node, created_at)"
            " VALUES (?, 'running', ?, ?, ?, ?)",
            (graph, dumps(inputs), parent_run_id, from_node, _now()),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def finish_run(
        self, run_id: int, *, status: RunStatus, output: Any = None, error: str | None = None
    ) -> None:
        with self._tx():
            cur = self._db.execute(
                "UPDATE runs SET status = ?, output = ?, error = ?, finished_at = ? WHERE id = ?",
                (status, dumps(output) if output is not None else None, error, _now(), run_id),
            )
        if cur.rowcount == 0:
            raise StoreError(f"run {run_id} does not exist")

    def mark_running(self, run_id: int) -> None:
        """Reopen a finished run for an in-place retry."""
        with self._tx():
            self._db.execute(
                "UPDATE runs SET status = 'running', error = NULL, finished_at = NULL WHERE id = ?",
                (run_id,),
            )

    def get_run(self, run_id: int) -> RunRecord:
        row = self._db.execute(f"SELECT {_RUN_COLS} FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise StoreError(f"run {run_id} does not exist")
        return RunRecord(**row)

    def list_runs(self, *, graph: str | None = None) -> list[RunRecord]:
        sql = f"SELECT {_RUN_COLS} FROM runs"
        rows = self._db.execute(sql + (" WHERE graph = ?" if graph else ""), (graph,)).fetchall()
        return [RunRecord(**r) for r in rows]

    # -- attempts ---------------------------------------------------------------

    def start_attempt(
        self,
        run_id: int,
        *,
        seq: int,
        node_id: str,
        inputs: Any,
        state_before: Any,
        model: str | None = None,
        parent_attempt_id: int | None = None,
    ) -> int:
        with self._tx():
            cur = self._db.execute(
                "INSERT INTO attempts (run_id, seq, node_id, status, inputs, state_before, model,"
                " started_at, parent_attempt_id) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?)",
                (
                    run_id,
                    seq,
                    node_id,
                    dumps(inputs),
                    dumps(state_before),
                    model,
                    _now(),
                    parent_attempt_id,
                ),
            )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def finish_attempt(
        self,
        attempt_id: int,
        *,
        status: AttemptStatus,
        output: Any = None,
        error: str | None = None,
        usage: Any = None,
    ) -> None:
        with self._tx():
            cur = self._db.execute(
                "UPDATE attempts SET status = ?, output = ?, error = ?, usage = ?, finished_at = ?"
                " WHERE id = ?",
                (
                    status,
                    dumps(output) if output is not None else None,
                    error,
                    dumps(usage) if usage is not None else None,
                    _now(),
                    attempt_id,
                ),
            )
        if cur.rowcount == 0:
            raise StoreError(f"attempt {attempt_id} does not exist")

    def get_attempt(self, attempt_id: int) -> AttemptRecord:
        row = self._db.execute(
            f"SELECT {_ATTEMPT_COLS} FROM attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
        if row is None:
            raise StoreError(f"attempt {attempt_id} does not exist")
        return AttemptRecord(**row)

    def list_attempts(self, run_id: int) -> list[AttemptRecord]:
        rows = self._db.execute(
            f"SELECT {_ATTEMPT_COLS} FROM attempts WHERE run_id = ? ORDER BY seq", (run_id,)
        ).fetchall()
        return [AttemptRecord(**r) for r in rows]

    def copy_attempt(self, attempt_id: int, run_id: int, *, seq: int) -> int:
        """A ``copied`` attempt in ``run_id`` that points at the original; artifacts come along."""
        src = self.get_attempt(attempt_id)
        with self._tx():
            new_id = self.start_attempt(
                run_id,
                seq=seq,
                node_id=src.node_id,
                inputs=loads(src.inputs),
                state_before=loads(src.state_before),
                model=src.model,
                parent_attempt_id=attempt_id,
            )
            self.finish_attempt(
                new_id,
                status="copied",
                output=loads(src.output),
                usage=loads(src.usage),
            )
            self._db.execute(
                "INSERT INTO artifacts (attempt_id, name, sha256)"
                " SELECT ?, name, sha256 FROM artifacts WHERE attempt_id = ?",
                (new_id, attempt_id),
            )
        return new_id

    def lineage(self, run_id: int) -> list[AttemptRecord]:
        """Every attempt of a run, with copies resolved to the original attempt."""
        out: list[AttemptRecord] = []
        for a in self.list_attempts(run_id):
            origin = a
            while origin.parent_attempt_id is not None and origin.is_copy:
                origin = self.get_attempt(origin.parent_attempt_id)
            out.append(origin)
        return out

    # -- artifacts --------------------------------------------------------------

    def save_artifact(
        self, attempt_id: int, name: str, content: bytes | str, *, media_type: str
    ) -> str:
        data = content.encode("utf-8") if isinstance(content, str) else content
        sha = hashlib.sha256(data).hexdigest()
        # blobs are content-addressed, so a file left behind by a rolled-back
        # transaction is never wrong — write it outside the transaction
        path = None
        if len(data) >= self.blob_threshold:
            path = self.blob_dir / sha
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        with self._tx():
            if self._db.execute("SELECT 1 FROM blobs WHERE sha256 = ?", (sha,)).fetchone() is None:
                self._db.execute(
                    "INSERT INTO blobs (sha256, media_type, size, path, content) VALUES (?, ?, ?, ?, ?)",
                    (
                        sha,
                        media_type,
                        len(data),
                        str(path) if path else None,
                        None if path else data,
                    ),
                )
            self._db.execute(
                "INSERT OR REPLACE INTO artifacts (attempt_id, name, sha256) VALUES (?, ?, ?)",
                (attempt_id, name, sha),
            )
        return sha

    def artifacts(self, run_id: int) -> list[ArtifactRecord]:
        rows = self._db.execute(
            _ARTIFACT_SELECT + " WHERE t.run_id = ? ORDER BY a.attempt_id, a.name", (run_id,)
        ).fetchall()
        return [ArtifactRecord(**r) for r in rows]

    def artifact_named(self, attempt_id: int, name: str) -> ArtifactRecord | None:
        row = self._db.execute(
            _ARTIFACT_SELECT + " WHERE a.attempt_id = ? AND a.name = ?", (attempt_id, name)
        ).fetchone()
        return ArtifactRecord(**row) if row is not None else None

    def read_blob(self, sha256: str) -> bytes:
        row = self._db.execute(
            "SELECT content, path FROM blobs WHERE sha256 = ?", (sha256,)
        ).fetchone()
        if row is None:
            raise StoreError(f"blob {sha256} does not exist")
        return row["content"] if row["path"] is None else Path(row["path"]).read_bytes()
