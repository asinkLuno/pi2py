"""Rich flow renderer + CLI: run summary lines, sessions table, inspect."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from pi2py.cli import main
from pi2py.render_flow import FlowRunSummary, summary_line
from pi2py.session import JsonlSessionRecorder, parse_session

# ---------------------------------------------------------------- fixtures


def _record_session(tmp_path: Path) -> JsonlSessionRecorder:
    rec = JsonlSessionRecorder(
        tmp_path, flow_name="demo", task="smoke", model="m1"
    )
    rec.record_step(
        node="Plan",
        round_=1,
        started_at=1000,
        finished_at=1410,
        effective_config={"providerId": "p", "model": "m1", "thinkingLevel": "high"},
        transition="→ Code",
        usage={"input": 64, "output": 180},
        state_snapshot={"task": "smoke"},
    )
    rec.record_step(
        node="Code",
        round_=2,
        started_at=1500,
        finished_at=1980,
        effective_config={"providerId": "p", "model": "m1", "thinkingLevel": "medium"},
        transition="REJECTED → Code",
        usage={"input": 100, "output": 60},
    )
    rec.finish(total_usage={"input": 164, "output": 240, "total": 404}, rounds=2)
    return rec


def _render(renderable: Any) -> str:
    console = Console(width=100, force_terminal=False, no_color=True)
    with console.capture() as capture:
        console.print(renderable)
    return capture.get()


# ------------------------------------------------------------- renderer


def test_summary_line_shows_node_config_and_usage() -> None:
    step = {
        "node": "Plan",
        "round": 1,
        "status": "ok",
        "elapsedMs": 410,
        "effectiveConfig": {"model": "dots3-note-prev", "thinkingLevel": "high"},
        "usage": {"input": 64, "output": 180, "total": 244},
        "transition": "→ Code",
    }
    text = summary_line(step)
    plain = text.plain
    assert "Plan" in plain
    assert "(r1)" in plain
    assert "dots3-note-prev · high" in plain
    assert "0.41s" in plain
    assert "244 tok (64→180)" in plain
    assert "→ Code" in plain


def test_summary_line_marks_errors_and_rejections() -> None:
    step = {
        "node": "Review",
        "round": 1,
        "status": "error",
        "elapsedMs": 150,
        "effectiveConfig": {},
        "usage": {},
        "transition": "REJECTED → Code",
    }
    text = summary_line(step)
    assert "ERROR" in text.plain
    assert "REJECTED → Code" in text.plain


def test_flow_run_summary_renders_totals_and_share_bars() -> None:
    rec = _record_session(Path(__import__("tempfile").gettempdir()) / "pi2py-test-render")
    detail = parse_session(rec.path)
    out = _render(FlowRunSummary(detail).render())
    assert "0.89s" in out  # 410 + 480 ms of steps
    assert "404 tok" in out
    assert "slowest" in out and "Code" in out
    assert "█" in out and "░" in out
    assert "m1" in out and "high" in out and "medium" in out


def test_flow_run_summary_with_no_end_still_renders() -> None:
    rec = JsonlSessionRecorder(
        Path(__import__("tempfile").gettempdir()) / "pi2py-test-render-empty",
        flow_name="x",
    )
    rec.record_step(node="Only", started_at=0, finished_at=50)
    detail = parse_session(rec.path)
    out = _render(FlowRunSummary(detail).render())
    assert "Only" in out


# ------------------------------------------------------------------ CLI


def test_cli_inspect_renders_panel_table_and_tree(
    tmp_path: Path, capsys: Any
) -> None:
    rec = _record_session(tmp_path)
    code = main(["inspect", str(rec.path), "--full"])
    out = capsys.readouterr().out
    assert code == 0
    assert "demo · smoke" in out
    assert "overrides: none" in out
    assert "Plan" in out and "Code" in out
    assert "→ Code" in out
    assert "REJECTED" in out


def test_cli_inspect_step_filter_and_json(tmp_path: Path, capsys: Any) -> None:
    rec = _record_session(tmp_path)
    code = main(["inspect", str(rec.path), "--step", "2"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Code #2" in out and "Plan #1" not in out

    capsys.readouterr()
    code = main(["inspect", str(rec.path), "--json"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert json.loads(lines[-1])["type"] == "session_end"


def test_cli_sessions_lists_and_marks_status(tmp_path: Path, capsys: Any) -> None:
    rec = _record_session(tmp_path)
    code = main(["sessions", "--dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "demo" in out
    assert rec.id[:8] in out


def test_cli_sessions_on_missing_dir_is_empty(tmp_path: Path, capsys: Any) -> None:
    code = main(["sessions", "--dir", str(tmp_path / "nope")])
    assert code == 0
    out = capsys.readouterr().out
    assert "pi2py sessions" in out


def test_cli_inspect_missing_session_exits(tmp_path: Path) -> None:
    try:
        main(["inspect", "does-not-exist", "--dir", str(tmp_path)])
    except SystemExit as exc:
        assert "session not found" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
