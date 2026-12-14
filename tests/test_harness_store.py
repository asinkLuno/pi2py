"""RunStore: runs → attempts, copied lineage, content-addressed artifacts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pi2py.harness.db import RunStore, StoreError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    with RunStore(tmp_path / "runs.db", blob_dir=tmp_path / "blobs", blob_threshold=16) as s:
        yield s


def test_attempt_lifecycle_and_run_fields(store: RunStore) -> None:
    run_id = store.create_run("g", {"topic": "x"})
    assert run_id == 1
    attempt = store.start_attempt(
        run_id, seq=1, node_id="a", inputs="in", state_before={"n": 0}, model="m"
    )
    store.finish_attempt(attempt, status="completed", output="out", usage={"cost": 0.5})
    store.finish_run(run_id, status="completed", output="out")

    run = store.get_run(run_id)
    assert (run.status, run.inputs, run.output, run.is_rerun) == (
        "completed",
        '{"topic": "x"}',
        '"out"',
        False,
    )
    a = store.list_attempts(run_id)[0]
    assert (a.node_id, a.status, a.output, a.model, a.parent_attempt_id) == (
        "a",
        "completed",
        '"out"',
        "m",
        None,
    )
    assert a.finished_at is not None


def test_same_node_twice_in_one_run_needs_a_new_seq(store: RunStore) -> None:
    run_id = store.create_run("g", None)
    store.start_attempt(run_id, seq=1, node_id="a", inputs=None, state_before=None)
    with pytest.raises(Exception, match="UNIQUE"):
        store.start_attempt(run_id, seq=1, node_id="a", inputs=None, state_before=None)


def test_copy_attempt_keeps_lineage_and_artifacts(store: RunStore) -> None:
    parent = store.create_run("g", "i")
    a1 = store.start_attempt(parent, seq=1, node_id="a", inputs="i", state_before=None, model="m")
    store.finish_attempt(a1, status="completed", output="o1", usage={"cost": 1.0})
    store.save_artifact(a1, "notes.txt", "n1", media_type="text/plain")
    store.finish_run(parent, status="completed", output="o1")

    child = store.create_run("g", "i", parent_run_id=parent, from_node="b")
    copy = store.copy_attempt(a1, child, seq=1)

    c = store.get_attempt(copy)
    assert c.status == "copied"
    assert c.parent_attempt_id == a1
    assert c.output == '"o1"'
    assert [(x.name, x.sha256) for x in store.artifacts(child)] == [
        (x.name, x.sha256) for x in store.artifacts(parent)
    ]
    assert store.lineage(child)[0].id == a1
    assert store.get_run(child).parent_run_id == parent
    assert store.get_run(child).from_node == "b"
    assert [r.id for r in store.list_runs(graph="g")] == [parent, child]


def test_artifacts_are_content_addressed_and_spill_to_files(
    store: RunStore, tmp_path: Path
) -> None:
    run_id = store.create_run("g", None)
    a1 = store.start_attempt(run_id, seq=1, node_id="a", inputs=None, state_before=None)
    a2 = store.start_attempt(run_id, seq=2, node_id="b", inputs=None, state_before=None)
    small = store.save_artifact(a1, "s", "same", media_type="text/plain")
    assert store.save_artifact(a2, "other name", "same", media_type="text/plain") == small
    assert (
        store.save_artifact(a1, "s", "same again but different", media_type="text/plain") != small
    )

    big = store.save_artifact(a1, "big", b"x" * 64, media_type="application/octet-stream")
    assert (tmp_path / "blobs" / big).exists()
    assert store.read_blob(big) == b"x" * 64
    assert store.read_blob(small) == b"same"
    # same name on the same attempt replaces the link
    assert sorted(x.name for x in store.artifacts(run_id)) == ["big", "other name", "s"]


def test_unknown_ids_raise_store_error(store: RunStore) -> None:
    with pytest.raises(StoreError, match="run 7"):
        store.get_run(7)
    with pytest.raises(StoreError):
        store.read_blob("0" * 64)
    with pytest.raises(StoreError):
        store.finish_attempt(9, status="completed")
