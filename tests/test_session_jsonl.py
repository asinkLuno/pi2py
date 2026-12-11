"""JSONL session recorder: protocol, aggregation, credential red line."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

from pi2py.session import JsonlSessionRecorder, list_sessions, parse_session

if TYPE_CHECKING:
    from pathlib import Path


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _recorder(tmp_path: Path) -> JsonlSessionRecorder:
    return JsonlSessionRecorder(
        tmp_path,
        flow_name="plan-code-review",
        task="demo",
        model="dots3-note-prev",
        default_thinking_level="medium",
        runtime_overrides=["Plan.thinking=max"],
    )


def _config(
    provider: str = "dianxian-note", model: str = "dots3-note-prev", level: str = "high"
) -> dict:
    return {
        "providerId": provider,
        "model": model,
        "thinkingLevel": level,
    }


def test_first_line_is_session_header(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    records = _read(rec.path)
    assert records[0]["type"] == "session"
    header = records[0]
    assert header["version"] == 1
    assert header["kind"] == "flow"
    assert header["flowName"] == "plan-code-review"
    assert header["task"] == "demo"
    assert header["model"] == "dots3-note-prev"
    assert header["defaultThinkingLevel"] == "medium"
    assert header["runtimeOverrides"] == ["Plan.thinking=max"]
    assert isinstance(header["startedAt"], int)
    # <YYYYMMDD-ish timestamp>_<safe_flow>_<6hex>.jsonl
    stem = rec.path.stem
    parts = stem.split("_")
    assert parts[1] == "plan-code-review"
    assert len(parts[-1]) == 6


def test_step_line_protocol(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    rec.record_step(
        node="Plan",
        role="architect",
        round_=1,
        started_at=1000,
        finished_at=1412,
        effective_config=_config(),
        transition="→ Code",
        prompt="任务：...",
        output="1. ...",
        usage={"input": 64, "output": 180},
        state_snapshot={"task": "demo"},
    )
    rec.record_step(
        node="Code",
        round_=1,
        started_at=2000,
        finished_at=2480,
        effective_config=_config(level="medium"),
        usage={"input": 140, "output": 228},
    )
    records = _read(rec.path)
    assert records[0]["type"] == "session"
    step1, step2 = records[1], records[2]
    assert step1["type"] == "step"
    assert step1["id"] == "s1"
    assert step2["id"] == "s2"
    assert step1["seq"] == 1
    assert step2["seq"] == 2
    assert step1["node"] == "Plan"
    assert step1["role"] == "architect"
    assert step1["round"] == 1
    assert step1["elapsedMs"] == 412
    assert step1["effectiveConfig"] == _config()
    assert step1["transition"] == "→ Code"
    assert step1["usage"] == {"input": 64, "output": 180, "total": 244}
    assert step1["status"] == "ok"
    assert step1["stateSnapshot"] == {"task": "demo"}
    assert "error" not in step1


def test_error_step_carries_error_field(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    rec.record_step(
        node="Code",
        started_at=1,
        finished_at=5,
        status="error",
        error="ProviderUnreachable: boom",
    )
    step = _read(rec.path)[1]
    assert step["status"] == "error"
    assert step["error"] == "ProviderUnreachable: boom"


def test_finish_writes_session_end(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    rec = _recorder(tmp_path)
    rec.record_step(
        node="Plan", started_at=now, finished_at=now + 100, usage={"input": 10, "output": 20}
    )
    rec.record_step(
        node="Code", started_at=now + 200, finished_at=now + 400, usage={"input": 30, "output": 40}
    )
    end = rec.finish(total_usage={"input": 40, "output": 60, "total": 100}, rounds=2, status="ok")
    records = _read(rec.path)
    assert records[-1]["type"] == "session_end"
    assert end["id"] == rec.id
    assert end["totalElapsedMs"] == 400
    assert end["totalUsage"] == {"input": 40, "output": 60, "total": 100}
    assert end["rounds"] == 2
    assert end["stepCount"] == 2
    assert end["status"] == "ok"


def test_every_line_ends_with_newline_and_utf8(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    rec.record_step(node="Plan", started_at=1, finished_at=2, prompt="中文提示")
    raw = rec.path.read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r" not in raw
    assert "中文提示".encode() in raw


def test_no_credentials_ever_hit_disk(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    rec.record_step(
        node="Plan",
        started_at=1,
        finished_at=2,
        effective_config={
            **_config(),
            "apiKey": "sk-secret",  # deliberately injected garbage
            "authorization": "Bearer sk-secret",
        },
        state_snapshot={"apiKey": "sk-secret", "nested": {"token": "t"}},
        usage={"apiKey": "sk-secret", "input": 5, "output": 5},
    )
    rec.finish()
    raw = rec.path.read_text(encoding="utf-8")
    assert "sk-secret" not in raw
    assert "Bearer" not in raw
    for record in _read(rec.path):
        blob = json.dumps(record)
        assert "apiKey" not in blob
        assert "authorization" not in blob


def test_parse_session_aggregates_per_node(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    rec.record_step(
        node="Plan",
        started_at=0,
        finished_at=100,
        effective_config=_config(),
        usage={"input": 64, "output": 180},
    )
    rec.record_step(
        node="Code",
        started_at=200,
        finished_at=700,
        effective_config=_config(level="medium"),
        usage={"input": 140, "output": 228},
    )
    rec.record_step(
        node="Review",
        started_at=800,
        finished_at=950,
        effective_config=_config(model="dots3-note-fast", level="low"),
        usage={"input": 164, "output": 48},
    )
    rec.record_step(
        node="Code",
        started_at=1000,
        finished_at=1500,
        effective_config=_config(level="medium"),
        usage={"input": 182, "output": 228},
    )
    rec.finish(total_usage={"input": 550, "output": 684, "total": 1234})

    detail = parse_session(rec.path)
    assert len(detail.steps) == 4
    assert detail.end is not None
    code = detail.node_stats["Code"]
    assert code.calls == 2
    assert code.total_elapsed_ms == 1000
    assert code.avg_elapsed_ms == 500.0
    assert code.total_tokens == 778
    assert code.models_used == ["dots3-note-prev"]
    assert code.thinking_levels == ["medium"]
    assert detail.node_stats["Review"].total_tokens == 212
    assert detail.slowest_node == "Code"
    assert detail.token_heaviest_node == "Code"


def test_parse_session_tolerates_missing_session_end(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    rec.record_step(node="Plan", started_at=0, finished_at=10)
    detail = parse_session(rec.path)
    assert detail.end is None
    assert detail.node_stats["Plan"].calls == 1


def test_list_sessions_skips_corrupt_files(tmp_path: Path) -> None:
    good = _recorder(tmp_path)
    good.record_step(node="Plan", started_at=0, finished_at=10)
    good.finish()
    (tmp_path / "garbage.jsonl").write_text("{not json\n", encoding="utf-8")
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")

    sessions = list_sessions(tmp_path)
    assert [s.id for s in sessions] == [good.id]
    summary = sessions[0]
    assert summary.flow_name == "plan-code-review"
    assert summary.status == "ok"
    assert summary.step_count == 1


def test_list_sessions_empty_dir(tmp_path: Path) -> None:
    assert list_sessions(tmp_path) == []
