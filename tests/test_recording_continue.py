"""Tests for resuming crashed or stopped runs into the same run file (--continue, issue #91)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from stubs import ReactPlayer

from napoleon.agents import GreedyAgent, ReActAgent
from napoleon.agents.base import Decision
from napoleon.civ6 import Civ6Backend
from napoleon.civ6.scripted import ScriptedSource
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.llm import ScriptedClient
from napoleon.metrics import compute_metrics
from napoleon.recording import (
    ContinueRecord,
    GapRecord,
    Recorder,
    RunFooter,
    RunHeader,
    StepRecord,
    iter_records,
    load_run,
)
from napoleon.replay import build_replay
from napoleon.runner import run_game
from napoleon.schema import Snapshot


class CrashAfter:
    """Wraps an agent and raises mid-run to simulate a process crash before footer."""

    def __init__(self, inner: GreedyAgent, *, after_actions: int, on_end_turn: bool | None = None):
        self.inner = inner
        self.name = inner.name
        self.after_actions = after_actions
        self.on_end_turn = on_end_turn
        self.count = 0
        self.crash_next = False

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def act(self, snapshot: Snapshot) -> Decision:
        if self.crash_next:
            raise RuntimeError("simulated mid-run crash")
        if self.on_end_turn is None and self.count >= self.after_actions:
            raise RuntimeError("simulated mid-run crash")
        self.count += 1
        decision = self.inner.act(snapshot)
        if self.on_end_turn is not None and self.count >= self.after_actions:
            is_end = decision.action.type == "end_turn"
            if is_end is self.on_end_turn:
                self.crash_next = True
        return decision


def _uninterrupted(path: Path, *, turns: int = 20, seed: int = 0) -> tuple[object, object]:
    env = CivEnv(FakeCivGame(max_turns=turns))
    metrics = run_game(env, GreedyAgent(), path, backend="fake", seed=seed)
    return metrics, load_run(path)


def test_continue_mid_game_matches_uninterrupted_run(tmp_path: Path):
    full_path = tmp_path / "full.jsonl"
    cont_path = tmp_path / "cont.jsonl"

    full_metrics, full_run = _uninterrupted(full_path, turns=20, seed=0)

    # Cut greedy mid-game with max_steps, then continue on the same live FakeCivGame.
    cut_steps = len(full_run.steps) // 2
    assert 0 < cut_steps < len(full_run.steps)

    env = CivEnv(FakeCivGame(max_turns=20))
    run_game(env, GreedyAgent(), cont_path, backend="fake", seed=0, max_steps=cut_steps)
    mid = load_run(cont_path)
    assert mid.footer is not None and mid.footer.reason == "step_limit"
    assert len(mid.steps) == cut_steps

    cont_metrics = run_game(
        env, GreedyAgent(), cont_path, backend="fake", seed=0, continue_run=True
    )
    cont_run = load_run(cont_path)

    assert cont_metrics == full_metrics
    assert [s.step for s in cont_run.steps] == list(range(len(cont_run.steps)))
    assert [s.turn for s in cont_run.steps] == [s.turn for s in full_run.steps]
    assert [s.action for s in cont_run.steps] == [s.action for s in full_run.steps]
    # Full snapshots remain strictly once per turn, with no duplicate on the resumed turn.
    full_snaps = [s.turn for s in cont_run.steps if s.snapshot is not None]
    assert full_snaps == sorted(set(full_snaps))
    assert cont_run.footer is not None and cont_run.footer.reason == "done"
    assert cont_run.footer.steps == len(cont_run.steps)

    records = list(iter_records(cont_path))
    headers = [r for r in records if isinstance(r, RunHeader)]
    continues = [r for r in records if isinstance(r, ContinueRecord)]
    gaps = [r for r in records if isinstance(r, GapRecord)]
    assert len(headers) == 1
    assert len(continues) == 1
    assert gaps == []
    assert continues[0].agent == "greedy"
    assert continues[0].cold_restart is False
    assert continues[0].from_step == cut_steps
    assert continues[0].commit is not None and len(continues[0].commit) >= 7


@pytest.mark.parametrize("on_end_turn", [False, True])
def test_continue_after_crash_produces_continuous_run_with_no_duplicate_or_lost_turns(
    tmp_path: Path, on_end_turn: bool
):
    full_path = tmp_path / "full.jsonl"
    crash_path = tmp_path / "crash.jsonl"

    full_metrics, full_run = _uninterrupted(full_path, turns=20, seed=3)

    env = CivEnv(FakeCivGame(max_turns=20))
    crasher = CrashAfter(GreedyAgent(), after_actions=10, on_end_turn=on_end_turn)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_game(env, crasher, crash_path, backend="fake", seed=3)

    # Crash left no footer on disk.
    crashed = load_run(crash_path)
    assert crashed.footer is None
    assert len(crashed.steps) >= 10
    assert crashed.steps[-1].result.turn_ended is on_end_turn

    # Resume into the same file and finish.
    resumed_metrics = run_game(
        env, GreedyAgent(), crash_path, backend="fake", seed=3, continue_run=True
    )
    resumed = load_run(crash_path)

    assert resumed_metrics == full_metrics
    assert [s.step for s in resumed.steps] == list(range(len(full_run.steps)))
    assert [s.turn for s in resumed.steps] == [s.turn for s in full_run.steps]
    assert [s.action for s in resumed.steps] == [s.action for s in full_run.steps]
    assert [s.turn for s in resumed.steps if s.snapshot is not None] == [
        s.turn for s in full_run.steps if s.snapshot is not None
    ]
    assert len(resumed.continues) == 1
    assert resumed.gaps == []
    assert resumed.footer is not None and resumed.footer.reason == "done"


def test_continue_is_idempotent_after_zero_step_crash_and_final_step_crash(tmp_path: Path):
    full_path = tmp_path / "full.jsonl"
    path = tmp_path / "idem.jsonl"
    full_metrics, full_run = _uninterrupted(full_path, turns=12, seed=1)

    env = CivEnv(FakeCivGame(max_turns=12))
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_game(env, CrashAfter(GreedyAgent(), after_actions=10), path, backend="fake", seed=1)

    # Crash again immediately on resume before taking a single step.
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_game(
            env,
            CrashAfter(GreedyAgent(), after_actions=0),
            path,
            backend="fake",
            seed=1,
            continue_run=True,
        )
    assert load_run(path).footer is None
    assert len(load_run(path).steps) == 10

    # Now resume to completion.
    metrics = run_game(env, GreedyAgent(), path, backend="fake", seed=1, continue_run=True)
    run = load_run(path)
    assert metrics == full_metrics
    assert [s.step for s in run.steps] == list(range(len(full_run.steps)))
    assert run.footer is not None and run.footer.reason == "done"

    # Also test crashing right after the final step (before RunFooter was written).
    end_path = tmp_path / "end-crash.jsonl"
    env2 = CivEnv(FakeCivGame(max_turns=6))
    run_game(env2, GreedyAgent(), end_path, backend="fake", seed=0)
    # Strip the footer line to simulate crashing right before rec.close().
    lines = end_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["kind"] == "footer"
    end_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    # env2 is already at snap.done == True; continuing writes the footer without extra steps.
    assert env2.observe().done is True
    m2 = run_game(env2, GreedyAgent(), end_path, backend="fake", seed=0, continue_run=True)
    run2 = load_run(end_path)
    assert run2.footer is not None and run2.footer.reason == "done"
    assert m2.steps == len(lines) - 2
    assert [s.step for s in run2.steps] == list(range(m2.steps))

    # Continuing again now refuses without changing the file.
    before = end_path.read_bytes()
    with pytest.raises(ValueError, match="already done"):
        run_game(env2, GreedyAgent(), end_path, backend="fake", seed=0, continue_run=True)
    assert end_path.read_bytes() == before


def test_continue_refuses_done_file_with_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "done.jsonl"
    _uninterrupted(path, turns=6, seed=0)
    before = path.read_bytes()

    code = main(["run", "--backend", "civ6", "--attach", "--continue", str(path)])
    err = capsys.readouterr().err
    assert code != 0
    assert "already done" in err
    assert path.read_bytes() == before

    # Even without --backend civ6, a done file is rejected immediately with a clear message.
    code2 = main(["run", "--continue", str(path)])
    err2 = capsys.readouterr().err
    assert code2 != 0
    assert "already done" in err2
    assert path.read_bytes() == before


def test_continue_turn_validation_and_gap_marker(tmp_path: Path):
    path = tmp_path / "gap.jsonl"
    env = CivEnv(FakeCivGame(max_turns=15))
    run_game(env, GreedyAgent(), path, backend="fake", seed=0, max_steps=12)
    mid = load_run(path)
    assert mid.footer is not None
    stopped_turn = mid.footer.final_snapshot.turn

    # A game whose turn is behind the recorded turn must be refused without touching the file.
    behind = CivEnv(FakeCivGame(max_turns=15))
    behind.reset("default", 0)
    assert behind.observe().turn < stopped_turn
    before = path.read_bytes()
    with pytest.raises(ValueError, match="before recorded turn"):
        run_game(behind, GreedyAgent(), path, backend="fake", seed=0, continue_run=True)
    assert path.read_bytes() == before

    # Advance the real game a couple of turns outside Napoleon, then continue.
    agent = GreedyAgent()
    agent.reset(0)
    snap = env.observe()
    target_turn = stopped_turn + 2
    while not snap.done and snap.turn < target_turn:
        snap, _ = env.step(agent.act(snap).action)
    assert snap.turn == target_turn

    # Crash once right after writing the gap marker (0 steps) to check gap idempotency too.
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_game(
            env,
            CrashAfter(GreedyAgent(), after_actions=0),
            path,
            backend="fake",
            seed=0,
            continue_run=True,
        )
    assert [(g.from_turn, g.to_turn) for g in load_run(path).gaps] == [(stopped_turn, target_turn)]

    # Resume again at the same turn: no duplicate gap marker, no invented steps.
    metrics = run_game(env, GreedyAgent(), path, backend="fake", seed=0, continue_run=True)
    run = load_run(path)
    assert [(g.from_turn, g.to_turn) for g in run.gaps] == [(stopped_turn, target_turn)]
    recorded_turns = {s.turn for s in run.steps}
    for skipped in range(stopped_turn, target_turn):
        if stopped_turn not in {s.turn for s in mid.steps}:
            assert skipped not in recorded_turns
    assert target_turn in recorded_turns
    assert [s.step for s in run.steps] == list(range(len(run.steps)))
    assert run.footer is not None and run.footer.reason == "done"
    assert metrics.final_score == run.footer.final_snapshot.player.score

    replay = build_replay(run)
    assert replay["run"]["gaps"] == [[stopped_turn, target_turn]]
    assert len(replay["steps"]) == len(run.steps)


def test_stateful_agent_continue_records_cold_restart(tmp_path: Path):
    path = tmp_path / "react.jsonl"
    env = CivEnv(FakeCivGame(max_turns=8))
    client = ScriptedClient(ReactPlayer(), model="stub-react")
    run_game(env, ReActAgent(client), path, backend="fake", seed=0, max_steps=4)

    fresh_client = ScriptedClient(ReactPlayer(), model="stub-react-2")
    run_game(env, ReActAgent(fresh_client), path, backend="fake", seed=0, continue_run=True)
    run = load_run(path)
    assert len(run.continues) == 1
    assert run.continues[0].agent == "react"
    assert run.continues[0].cold_restart is True
    assert run.continues[0].config["model"] == "stub-react-2"


def test_old_run_file_without_continue_loads_unchanged(tmp_path: Path):
    path = tmp_path / "legacy.jsonl"
    env = CivEnv(FakeCivGame(max_turns=5))
    snap = env.reset("default", 0)
    header = RunHeader(backend="fake", scenario="default", seed=0, agent="greedy")
    with Recorder(path, header) as rec:
        while not snap.done:
            action = GreedyAgent().act(snap).action
            nxt, result = env.step(action)
            rec.record(snap, action, result)
            snap = nxt
        rec.close(snap)

    raw_kinds = [json.loads(ln)["kind"] for ln in path.read_text(encoding="utf-8").splitlines()]
    assert set(raw_kinds) == {"header", "step", "footer"}

    run = load_run(path)
    assert run.continues == []
    assert run.gaps == []
    assert run.header == header
    assert run.footer is not None and run.footer.reason == "done"
    m = compute_metrics(run)
    assert m.turns_played == 5
    replay = build_replay(run)
    assert "continues" not in replay["run"] and "gaps" not in replay["run"]


def test_napoleon_replay_on_continued_file_gives_one_replay_with_all_turns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    full_path = tmp_path / "full.jsonl"
    cont_path = tmp_path / "cont.jsonl"
    _, full_run = _uninterrupted(full_path, turns=20, seed=2)

    env = CivEnv(FakeCivGame(max_turns=20))
    run_game(
        env, GreedyAgent(), cont_path, backend="fake", seed=2, max_steps=len(full_run.steps) // 2
    )
    run_game(env, GreedyAgent(), cont_path, backend="fake", seed=2, continue_run=True)

    assert main(["replay", str(cont_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    replay_json = cont_path.with_suffix(".replay.json")
    replay_html = cont_path.with_suffix(".replay.html")
    assert replay_json.exists() and replay_html.exists()

    continued = json.loads(replay_json.read_text(encoding="utf-8"))
    baseline = json.loads(json.dumps(build_replay(full_run)))

    assert [f["turn"] for f in continued["frames"]] == [f["turn"] for f in baseline["frames"]]
    assert summary["turns"] == len(baseline["frames"])
    assert len(continued["steps"]) == len(baseline["steps"])
    assert continued["totals"] == baseline["totals"]
    assert continued["series"] == baseline["series"]
    assert continued["run"]["ended"] == "done"
    assert continued["run"]["continues"] == 1


def test_cli_continue_end_to_end_against_civ6_attach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import napoleon.civ6.live as live

    source = ScriptedSource()
    path = tmp_path / "live.jsonl"

    def connect(saves, port=4318, max_turns=None, attach=False):
        return Civ6Backend(source, saves, max_turns=max_turns, attach=attach)

    monkeypatch.setattr(live, "connect", connect)

    # First run loads default save and stops mid-game at 6 steps.
    code = main(
        [
            "run",
            "--backend",
            "civ6",
            "--agent",
            "greedy",
            "--turns",
            "6",
            "--max-steps",
            "6",
            "--out",
            str(path),
        ]
    )
    assert code == 0
    capsys.readouterr()
    assert load_run(path).footer is not None
    assert load_run(path).footer.reason == "step_limit"

    # Continue on the same in-progress ScriptedSource via --attach --continue.
    code = main(
        [
            "run",
            "--backend",
            "civ6",
            "--attach",
            "--agent",
            "greedy",
            "--turns",
            "6",
            "--continue",
            str(path),
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run_file"] == str(path)
    run = load_run(path)
    assert run.footer is not None and run.footer.reason == "done"
    assert len(run.continues) == 1
    assert [s.step for s in run.steps] == list(range(len(run.steps)))


def test_cli_continue_validation_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    missing = tmp_path / "missing.jsonl"
    assert main(["run", "--backend", "civ6", "--attach", "--continue", str(missing)]) == 2
    assert "does not exist" in capsys.readouterr().err

    unfinished = tmp_path / "unfinished.jsonl"
    env = CivEnv(FakeCivGame(max_turns=10))
    run_game(env, GreedyAgent(), unfinished, backend="fake", seed=0, max_steps=3)

    assert main(["run", "--backend", "civ6", "--continue", str(unfinished)]) == 2
    assert "--attach" in capsys.readouterr().err

    assert main(["run", "--backend", "fake", "--continue", str(unfinished)]) == 2
    assert "--backend civ6 --attach" in capsys.readouterr().err

    assert (
        main(
            [
                "run",
                "--backend",
                "civ6",
                "--attach",
                "--continue",
                str(unfinished),
                "--episodes",
                "2",
            ]
        )
        == 2
    )
    assert "--episodes" in capsys.readouterr().err

    assert (
        main(
            [
                "run",
                "--backend",
                "civ6",
                "--attach",
                "--continue",
                str(unfinished),
                "--out",
                str(tmp_path / "other.jsonl"),
            ]
        )
        == 2
    )
    assert "--out" in capsys.readouterr().err


def test_live_run_script_continue_dry_run(tmp_path: Path):
    res = subprocess.run(
        ["bash", "-n", "scripts/live-run.sh"], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr

    # Exercise scripts/live-run.sh --continue --dry-run with a stub civ_mcp module.
    import os
    import sys

    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "civ_mcp.py").write_text("", encoding="utf-8")
    wrapper = tmp_path / "py"
    wrapper.write_text(
        f'#!/usr/bin/env bash\nPYTHONPATH="{stub_dir}:${{PYTHONPATH:-}}" '
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    script_env = {**os.environ, "NAPOLEON_PYTHON": str(wrapper)}

    unfinished = tmp_path / "greedy-run.jsonl"
    env = CivEnv(FakeCivGame(max_turns=10))
    run_game(env, GreedyAgent(), unfinished, backend="fake", seed=0, max_steps=5)

    proc = subprocess.run(
        [
            "bash",
            "scripts/live-run.sh",
            "greedy",
            "--dry-run",
            "--allow-dirty",
            "--continue",
            str(unfinished),
        ],
        env=script_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"--continue {unfinished}" in proc.stdout
    assert f"log would be {unfinished.with_suffix('.log')}" in proc.stdout

    # Done file fails dry-run preflight cleanly.
    run_game(env, GreedyAgent(), unfinished, backend="fake", seed=0, continue_run=True)
    proc_done = subprocess.run(
        [
            "bash",
            "scripts/live-run.sh",
            "greedy",
            "--dry-run",
            "--allow-dirty",
            "--continue",
            str(unfinished),
        ],
        env=script_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_done.returncode == 1
    assert "already done" in proc_done.stdout


def test_continue_handles_file_without_trailing_newline(tmp_path: Path):
    path = tmp_path / "no-nl.jsonl"
    env = CivEnv(FakeCivGame(max_turns=6))
    run_game(env, GreedyAgent(), path, backend="fake", seed=0, max_steps=4)
    path.write_text(path.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")

    run_game(env, GreedyAgent(), path, backend="fake", seed=0, continue_run=True)
    run = load_run(path)
    assert len(run.continues) == 1
    assert run.footer is not None and run.footer.reason == "done"
    assert all(
        isinstance(r, StepRecord | RunHeader | ContinueRecord | RunFooter)
        for r in iter_records(path)
    )
