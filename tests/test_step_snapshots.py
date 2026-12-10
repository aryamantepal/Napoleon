"""A run file lets a reader rebuild the snapshot every step's agent saw (issue #99)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ConfigDict, create_model
from stubs import PickLegal

from napoleon.agents import GreedyAgent
from napoleon.agents.base import Decision
from napoleon.agents.direct import DirectAgent
from napoleon.cli import main
from napoleon.compare_live import run_series
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.lessons.export import export
from napoleon.llm import ScriptedClient
from napoleon.metrics import compute_metrics
from napoleon.recording import (
    ContinueRecord,
    StepRecord,
    inspect_resume,
    iter_records,
    load_run,
    snapshot_hash,
)
from napoleon.replay import build_replay
from napoleon.runner import run_game
from napoleon.schema import SCHEMA_VERSION, Snapshot
from napoleon.snapdelta import apply, diff


class Spy:
    """Wraps an agent and keeps every snapshot it was asked to act on."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.name = inner.name
        self.seen: list[Snapshot] = []

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def config(self) -> dict:
        return self.inner.config() if hasattr(self.inner, "config") else {}

    def act(self, snapshot: Snapshot) -> Decision:
        self.seen.append(snapshot)
        return self.inner.act(snapshot)


def play(path: Path, agent, *, turns: int = 8, setup: str = "default", **kw):
    env = CivEnv(FakeCivGame(max_turns=turns, setup=setup))
    return run_game(env, agent, path, backend="fake", seed=0, max_steps=3000, **kw), env


def strip_deltas(path: Path, out: Path) -> Path:
    """The file as an older Napoleon wrote it: no ``delta`` key on any step."""
    lines = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        d.pop("delta", None)
        lines.append(json.dumps(d))
    out.write_text("\n".join(lines) + "\n")
    return out


@pytest.mark.parametrize("setup", ["default", "civbench"])
def test_greedy_run_rebuilds_every_snapshot_the_agent_saw(tmp_path, setup):
    spy = Spy(GreedyAgent())
    play(tmp_path / "g.jsonl", spy, setup=setup)
    run = load_run(tmp_path / "g.jsonl")
    rebuilt = list(run.step_snapshots())
    assert len(rebuilt) == len(run.steps) == len(spy.seen)
    assert rebuilt == spy.seen
    assert [snapshot_hash(s) for s in rebuilt] == [s.snapshot_hash for s in run.steps]
    assert run.snapshot_at(len(run.steps) // 2) == spy.seen[len(run.steps) // 2]
    # Full snapshots stay on the first step of a turn; the others are deltas.
    firsts = {s.turn: s.step for s in reversed(run.steps)}.values()
    assert {s.step for s in run.steps if s.snapshot is not None} == set(firsts)
    assert all(s.delta is not None for s in run.steps if s.snapshot is None)
    with pytest.raises(IndexError):
        run.snapshot_at(len(run.steps))


def test_stub_llm_run_rebuilds_every_snapshot_the_agent_saw(tmp_path):
    spy = Spy(DirectAgent(ScriptedClient(PickLegal())))
    play(tmp_path / "d.jsonl", spy, turns=5)
    run = load_run(tmp_path / "d.jsonl")
    assert len(run.steps) > 5  # several steps a turn
    assert list(run.step_snapshots()) == spy.seen


def test_delta_round_trips_and_is_small(tmp_path):
    play(tmp_path / "g.jsonl", GreedyAgent(), turns=12, setup="civbench")
    run = load_run(tmp_path / "g.jsonl")
    snaps = [s.model_dump(mode="json") for s in run.step_snapshots()]
    for a, b in zip(snaps, snaps[1:], strict=False):
        assert apply(a, diff(a, b)) == b
    assert diff(snaps[0], snaps[0]) == {}
    # Every top-level list field holds objects, which the list ops rely on.
    assert all(isinstance(i, dict) for v in snaps[-1].values() if isinstance(v, list) for i in v)
    deltas = [len(json.dumps(s.delta)) for s in run.steps if s.delta is not None]
    full = len(json.dumps(snaps[0]))
    assert deltas and sorted(deltas)[len(deltas) // 2] < full / 5  # the median step


def test_list_ops_handle_insert_remove_reorder():
    old = {"xs": [{"a": i} for i in range(6)], "n": 1}
    for new_xs in (
        [{"a": 0}, {"a": 9}, {"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}, {"a": 5}],  # insert
        [{"a": 0}, {"a": 2}, {"a": 3}],  # remove
        [{"a": 5}, {"a": 4}, {"a": 3}, {"a": 2}, {"a": 1}, {"a": 0}],  # reverse
        [{"a": 0}, {"a": 7}, {"a": 2}, {"a": 3}, {"a": 4}, {"a": 5}],  # change in place
        [],
    ):
        new = {"xs": new_xs, "n": 1}
        assert apply(old, diff(old, new)) == new
    assert diff(old, {"xs": old["xs"], "n": 1}) == {}
    assert diff(old, {"xs": old["xs"], "n": 2}) == {"n": 2}


def test_mid_turn_continue_keeps_every_snapshot_rebuildable(tmp_path):
    spy = Spy(GreedyAgent())
    play(tmp_path / "full.jsonl", spy, turns=10)
    full = load_run(tmp_path / "full.jsonl")
    cut = next(s.step for s in full.steps if s.snapshot is None)  # resume mid-turn
    env = CivEnv(FakeCivGame(max_turns=10))
    path = tmp_path / "cont.jsonl"
    run_game(env, GreedyAgent(), path, backend="fake", seed=0, max_steps=cut)
    assert load_run(path).steps[-1].turn == full.steps[cut].turn  # the cut is inside a turn
    run_game(env, GreedyAgent(), path, backend="fake", seed=0, continue_run=True)
    cont = load_run(path)
    assert cont.continues and len(cont.steps) == len(full.steps)
    assert list(cont.step_snapshots()) == spy.seen
    assert [s.snapshot is None for s in cont.steps] == [s.snapshot is None for s in full.steps]
    assert compute_metrics(cont) == compute_metrics(full)


def test_continue_into_an_old_format_file_mid_turn(tmp_path):
    spy = Spy(GreedyAgent())
    play(tmp_path / "full.jsonl", spy, turns=10)
    full = load_run(tmp_path / "full.jsonl")
    cut = next(  # the step before the cut is mid-turn too, so an old file lost its snapshot
        b.step
        for a, b in zip(full.steps, full.steps[1:], strict=False)
        if a.snapshot is b.snapshot is None
    )
    env = CivEnv(FakeCivGame(max_turns=10))
    path = tmp_path / "cont.jsonl"
    run_game(env, GreedyAgent(), path, backend="fake", seed=0, max_steps=cut)
    strip_deltas(path, path)  # an older Napoleon wrote the first part
    run_game(env, GreedyAgent(), path, backend="fake", seed=0, continue_run=True)
    cont = load_run(path)
    snaps = list(cont.step_snapshots())
    assert len(snaps) == len(full.steps)
    for k, (snap, step) in enumerate(zip(snaps, cont.steps, strict=True)):
        if k < cut and step.snapshot is None:
            assert snap is None  # the old part never stored it
        else:
            assert snap == spy.seen[k]
    assert cont.steps[cut].delta is not None and "$full" in cont.steps[cut].delta
    assert compute_metrics(cont) == compute_metrics(full)


def test_old_format_files_still_read(tmp_path):
    play(tmp_path / "new.jsonl", GreedyAgent(), turns=8)
    old_path = strip_deltas(tmp_path / "new.jsonl", tmp_path / "old.jsonl")
    new, old = load_run(tmp_path / "new.jsonl"), load_run(old_path)
    assert [r.kind for r in iter_records(old_path)] == [
        r.kind for r in iter_records(tmp_path / "new.jsonl")
    ]
    assert old.turn_snapshots() == new.turn_snapshots()
    assert compute_metrics(old) == compute_metrics(new)
    assert build_replay(old) == build_replay(new)
    assert run_series(old) == run_series(new)
    snaps = list(old.step_snapshots())
    assert [s is not None for s in snaps] == [s.snapshot is not None for s in old.steps]
    assert all(not s.has_snapshot for s in old.steps if s.snapshot is None)
    # Export keeps the steps whose snapshot the old file stored: the first of each turn.
    n = export([old_path], tmp_path / "old.out.jsonl", "raw")["records"]
    assert n == len({s.turn for s in old.steps})
    assert export([tmp_path / "new.jsonl"], tmp_path / "new.out.jsonl", "raw")["records"] == len(
        new.steps
    )


def test_export_has_one_record_per_step(tmp_path):
    play(tmp_path / "d.jsonl", DirectAgent(ScriptedClient(PickLegal())), turns=5)
    run = load_run(tmp_path / "d.jsonl")
    ok = sum(1 for s in run.steps if s.result.ok and s.action is not None)
    raw = export([tmp_path / "d.jsonl"], tmp_path / "raw.jsonl")
    assert raw["records"] == len(run.steps)
    rows = [json.loads(line) for line in (tmp_path / "raw.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == list(range(len(run.steps)))
    assert [Snapshot.model_validate(r["snapshot"]) for r in rows] == list(run.step_snapshots())
    for fmt in ("sft", "kto"):
        assert export([tmp_path / "d.jsonl"], tmp_path / f"{fmt}.jsonl", fmt)["records"] == ok
    sft = [json.loads(line) for line in (tmp_path / "sft.jsonl").read_text().splitlines()]
    # A later step's prompt shows that step's own snapshot, not the turn's first.
    later = next(r for r in sft if r["meta"]["step"] > 0 and r["meta"]["turn"] == 1)
    first = next(r for r in sft if r["meta"]["turn"] == 1)
    assert later["messages"][1]["content"] != first["messages"][1]["content"]


def test_steps_without_a_delta_leave_the_key_out(tmp_path):
    play(tmp_path / "g.jsonl", GreedyAgent())
    lines = [json.loads(line) for line in (tmp_path / "g.jsonl").read_text().splitlines()]
    steps = [d for d in lines if d["kind"] == "step"]
    firsts = [d for d in steps if d["snapshot"] is not None]
    assert firsts and len(firsts) < len(steps)
    assert all("delta" not in d for d in firsts)
    assert all(d["delta"] is not None for d in steps if d["snapshot"] is None)
    # Napoleon before deltas had the same step record without `delta` (extra="forbid"):
    # it reads every step line that has no delta.
    fields = {k: (f.annotation, f) for k, f in StepRecord.model_fields.items() if k != "delta"}
    old_step = create_model("OldStep", __config__=ConfigDict(extra="forbid"), **fields)
    for d in firsts:
        old_step.model_validate(d)


def test_a_file_from_a_newer_schema_asks_for_an_upgrade(tmp_path, capsys):
    path = tmp_path / "g.jsonl"
    play(path, GreedyAgent(), turns=3)
    header, *rest = path.read_text().splitlines()
    assert json.loads(header)["schema_version"] == SCHEMA_VERSION == "0.8"

    def write(head: dict, *extra: dict) -> None:
        path.write_text("\n".join([json.dumps(head), *rest, *map(json.dumps, extra)]) + "\n")

    # A newer header that also changed shape: the version is checked before the fields.
    write(json.loads(header) | {"schema_version": "0.10", "new_field": 1})
    with pytest.raises(ValueError, match=r"g\.jsonl:1: written with schema 0\.10 .*upgrade"):
        load_run(path)
    with pytest.raises(ValueError, match="upgrade napoleon"):
        inspect_resume(path)
    assert main(["metrics", str(path)]) == 2
    assert "upgrade napoleon" in capsys.readouterr().err
    # A newer napoleon resumed this file with --continue.
    newer = ContinueRecord(agent="greedy").model_dump(mode="json") | {"schema_version": "1.0"}
    write(json.loads(header), newer)
    with pytest.raises(ValueError, match=rf"g\.jsonl:{len(rest) + 2}: .*schema 1\.0"):
        load_run(path)
    # Older files still load, with or without a schema version.
    for version in ("0.7", "0.3"):
        write(json.loads(header) | {"schema_version": version})
        assert load_run(path).header.schema_version == version
    write({k: v for k, v in json.loads(header).items() if k != "schema_version"})
    assert load_run(path).header.schema_version == SCHEMA_VERSION
