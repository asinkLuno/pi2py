"""Plain-text JSONL session recording and offline analysis.

Every flow run appends one ``<ts>_<flow>_<hex>.jsonl`` file: a ``session``
header line, one ``step`` line per node execution, and a ``session_end``
summary written from a ``finally`` block. Lines are strictly ``\\n``-ended
UTF-8 so a crash never corrupts earlier lines and the files sync well
(Git / Syncthing) and query well offline (DuckDB, ``jq``, this module).

Security line: the recorder strips any key that looks like a credential
(``apiKey``, ``authorization``, ...) from every record it writes — config
is *named*, never carried.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = (
    "SESSION_VERSION",
    "JsonlSessionRecorder",
    "NodeStats",
    "SessionDetail",
    "SessionSummary",
    "list_sessions",
    "parse_session",
    "sanitize",
)

SESSION_VERSION = 1
"""Protocol version stamped into the session header line."""

_SENSITIVE_KEY_RE = re.compile(r"apikey|api_key|authorization|secret|token", re.IGNORECASE)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize(record: dict[str, Any]) -> dict[str, Any]:
    """Drop credential-shaped keys (recursively); config is named, not carried."""
    cleaned: dict[str, Any] = {}
    for key, value in record.items():
        if _SENSITIVE_KEY_RE.search(str(key)):
            continue
        if isinstance(value, dict):
            cleaned[key] = sanitize(value)
        elif isinstance(value, list):
            cleaned[key] = [
                sanitize(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


def _usage_totals(usage: dict[str, Any] | None) -> dict[str, int]:
    """Normalize a usage dict to ``input``/``output``/``total`` ints."""
    usage = usage or {}
    input_ = int(usage.get("input", 0) or 0)
    output = int(usage.get("output", 0) or 0)
    total = int(usage.get("total", 0) or 0) or input_ + output
    return {"input": input_, "output": output, "total": total}


class JsonlSessionRecorder:
    """Append-only JSONL session writer for one flow run.

    Created once by ``Flow.run`` when ``deps.session_dir`` is set. The
    header line lands on construction, ``record_step`` appends one line per
    node execution, and ``finish`` writes the closing summary — call it from
    a ``finally`` so a crashed run still gets its ``session_end``.
    """

    def __init__(
        self,
        session_dir: str | Path,
        *,
        flow_name: str,
        task: str = "",
        model: str = "",
        default_thinking_level: str = "default",
        runtime_overrides: list[str] | tuple[str, ...] = (),
        clock: Any = datetime.now,
    ) -> None:
        session_dir = Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        started_at = int(time.time() * 1000)
        self.id = f"{started_at}_{_safe_name(flow_name)}_{uuid.uuid4().hex[:6]}"
        self.path = session_dir / f"{self.id}.jsonl"
        self._header: dict[str, Any] = {
            "type": "session",
            "version": SESSION_VERSION,
            "id": self.id,
            "kind": "flow",
            "flowName": flow_name,
            "task": task,
            "model": model,
            "defaultThinkingLevel": default_thinking_level,
            "runtimeOverrides": list(runtime_overrides),
            "startedAt": started_at,
        }
        self._seq = 0
        self._append(self._header)

    def record_step(
        self,
        *,
        node: str,
        role: str | None = None,
        round_: int = 0,
        started_at: int,
        finished_at: int,
        effective_config: dict[str, Any] | None = None,
        transition: str = "",
        instructions: str | None = None,
        prompt: str = "",
        output: str = "",
        usage: dict[str, Any] | None = None,
        status: str = "ok",
        error: str | None = None,
        state_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one ``step`` line and return the record as written."""
        self._seq += 1
        record: dict[str, Any] = {
            "type": "step",
            "id": f"s{self._seq}",
            "parentId": None,
            "seq": self._seq,
            "node": node,
            "role": role,
            "round": round_,
            "startedAt": started_at,
            "finishedAt": finished_at,
            "elapsedMs": max(0, finished_at - started_at),
            "effectiveConfig": effective_config or {},
            "transition": transition,
            "instructions": instructions,
            "prompt": prompt,
            "output": output,
            "usage": _usage_totals(usage),
            "status": status,
        }
        if error is not None:
            record["error"] = error
        if state_snapshot is not None:
            record["stateSnapshot"] = state_snapshot
        self._append(record)
        return record

    def finish(
        self,
        *,
        total_usage: dict[str, Any] | None = None,
        rounds: int = 0,
        status: str = "ok",
    ) -> dict[str, Any]:
        """Append the ``session_end`` line (call from ``finally``)."""
        steps = parse_session(self.path).steps if self.path.exists() else []
        record: dict[str, Any] = {
            "type": "session_end",
            "id": self.id,
            "finishedAt": int(time.time() * 1000),
            "totalElapsedMs": max(
                0,
                (steps[-1]["finishedAt"] - self._header["startedAt"])
                if steps
                else 0,
            ),
            "totalUsage": _usage_totals(total_usage),
            "rounds": rounds,
            "stepCount": len(steps),
            "status": status,
        }
        self._append(record)
        return record

    def _append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sanitize(record), ensure_ascii=False) + "\n")


def _safe_name(name: str) -> str:
    return _SAFE_NAME_RE.sub("_", name).strip("._") or "flow"


@dataclass
class SessionSummary:
    """One row of :func:`list_sessions`."""

    id: str
    flow_name: str
    status: str
    rounds: int
    step_count: int
    total_elapsed_ms: int
    total_tokens: int
    path: Path


@dataclass
class NodeStats:
    """Per-node aggregates computed by :func:`parse_session`."""

    node: str
    calls: int = 0
    models_used: list[str] = field(default_factory=list)
    thinking_levels: list[str] = field(default_factory=list)
    total_elapsed_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    errors: int = 0

    @property
    def avg_elapsed_ms(self) -> float:
        return self.total_elapsed_ms / self.calls if self.calls else 0.0


@dataclass
class SessionDetail:
    """A parsed session: header, steps, per-node aggregates, bottlenecks."""

    header: dict[str, Any]
    steps: list[dict[str, Any]]
    end: dict[str, Any] | None
    node_stats: dict[str, NodeStats]
    slowest_node: str | None
    token_heaviest_node: str | None

    @property
    def total_elapsed_ms(self) -> int:
        from_end = int((self.end or {}).get("totalElapsedMs", 0) or 0)
        if from_end:
            return from_end
        return sum(int(s.get("elapsedMs", 0) or 0) for s in self.steps)

    @property
    def total_usage(self) -> dict[str, int]:
        return _usage_totals((self.end or {}).get("totalUsage"))

    def share_bars(self, stats: NodeStats, key: str, width: int = 12) -> str:
        """A ``████░░`` bar of this node's share of the given total."""
        total = sum(getattr(s, key) for s in self.node_stats.values())
        if total <= 0:
            return "░" * width
        filled = round(width * getattr(stats, key) / total)
        return "█" * filled + "░" * (width - filled)


def parse_session(path: str | Path) -> SessionDetail:
    """Parse one session ``.jsonl`` into :class:`SessionDetail`.

    Aggregates per node (calls, elapsed, tokens, errors), names the slowest
    node and the token-heaviest node. Tolerates a missing ``session_end``
    (crashed runs still parse).
    """
    header: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    end: dict[str, Any] | None = None
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            kind = record.get("type")
            if kind == "session":
                header = record
            elif kind == "step":
                steps.append(record)
            elif kind == "session_end":
                end = record

    stats: dict[str, NodeStats] = {}
    for step in steps:
        node = str(step.get("node", "?"))
        ns = stats.setdefault(node, NodeStats(node=node))
        ns.calls += 1
        ns.total_elapsed_ms += int(step.get("elapsedMs", 0) or 0)
        usage = _usage_totals(step.get("usage"))
        ns.input_tokens += usage["input"]
        ns.output_tokens += usage["output"]
        ns.total_tokens += usage["total"]
        if step.get("status") == "error":
            ns.errors += 1
        config = step.get("effectiveConfig") or {}
        model = str(config.get("model", ""))
        if model and model not in ns.models_used:
            ns.models_used.append(model)
        level = str(config.get("thinkingLevel", ""))
        if level and level not in ns.thinking_levels:
            ns.thinking_levels.append(level)

    slowest = max(stats, key=lambda n: stats[n].total_elapsed_ms, default=None)
    heaviest = max(stats, key=lambda n: stats[n].total_tokens, default=None)
    return SessionDetail(
        header=header,
        steps=steps,
        end=end,
        node_stats=stats,
        slowest_node=slowest,
        token_heaviest_node=heaviest,
    )


def list_sessions(
    directory: str | Path = "logs/sessions", limit: int = 20
) -> list[SessionSummary]:
    """Newest-first summaries of the sessions in ``directory``.

    Corrupt or partial files are skipped, not raised — a half-synced file
    must not hide the rest of the list.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    summaries: list[SessionSummary] = []
    for path in sorted(directory.glob("*.jsonl"), reverse=True):
        try:
            detail = parse_session(path)
        except (json.JSONDecodeError, OSError):
            continue
        header = detail.header
        if not header:
            continue
        summaries.append(
            SessionSummary(
                id=str(header.get("id", path.stem)),
                flow_name=str(header.get("flowName", "?")),
                status=str((detail.end or {}).get("status", "running")),
                rounds=int((detail.end or {}).get("rounds", 0) or 0),
                step_count=len(detail.steps),
                total_elapsed_ms=detail.total_elapsed_ms,
                total_tokens=detail.total_usage["total"],
                path=path,
            )
        )
        if len(summaries) >= limit:
            break
    return summaries
