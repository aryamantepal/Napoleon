"""Play one game with one agent, record it, and return its metrics."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from napoleon.agents.base import Agent, Decision
from napoleon.env import CivEnv
from napoleon.metrics import RunMetrics, compute_metrics
from napoleon.recording import (
    ContinueRecord,
    GapRecord,
    Recorder,
    Run,
    RunFooter,
    RunHeader,
    StepRecord,
    inspect_resume,
    load_run,
)
from napoleon.schema import EndTurn

# After this many refusals of the same action in a row, the runner ends the turn for the agent.
STUCK_LIMIT = 5
# The agent event that marks a turn the runner ended because the agent used its step budget.
FORCED_END_TURN = "forced_end_turn"

# Agents that keep in-memory state across turns and therefore restart cold on --continue.
STATEFUL_AGENTS = frozenset({"react", "reflexion", "voyager", "continual", "mastaba"})


def current_commit(repo: Path | None = None) -> str | None:
    """Return the current git HEAD commit hash, or ``None`` if unavailable."""
    cmd = ["git", *(["-C", str(repo)] if repo is not None else []), "rev-parse", "HEAD"]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
    except OSError:
        return None
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and sha else None


def run_game(
    env: CivEnv,
    agent: Agent,
    out: str | Path,
    *,
    backend: str,
    scenario: str = "default",
    seed: int = 0,
    max_steps: int = 100_000,
    stuck_limit: int | None = None,
    steps_per_turn: int | None = None,
    continue_run: bool = False,
) -> RunMetrics:
    """Run until the game ends or ``max_steps`` is hit. The run file is written either way.

    An agent that sends the same action ``stuck_limit`` times in a row within one turn gets
    an ``end_turn`` sent in its place, so one agent bug can't burn every step of a long run.

    With ``steps_per_turn``, a turn has at most that many steps: if the agent has not ended the
    turn by the last of them, the runner spends it on ending the turn without asking the agent,
    past any blockers (``CivEnv.force_end_turn``), and records a ``forced_end_turn`` agent
    event on that step. The game goes on, so a looping agent loses turns, not the game.

    When ``continue_run`` is true, appends to an existing unfinished run file at ``out`` from
    an already-running backend (``env.attach()``) instead of resetting the game or writing a
    new header.
    """
    prior_steps: list[StepRecord] = []
    if continue_run:
        state = inspect_resume(out)
        agent.reset(seed)
        attach = getattr(agent, "attach_run", None)
        if attach is not None:
            attach(Path(out))
        snap = env.attach()
        config = agent.config() if hasattr(agent, "config") else {}
        gap: GapRecord | None = None
        if state.expected_turn is not None:
            if snap.turn < state.expected_turn:
                raise ValueError(
                    f"{out}: live game is at turn {snap.turn}, before recorded turn "
                    f"{state.expected_turn}"
                )
            if snap.turn > state.expected_turn:
                gap = GapRecord(from_turn=state.expected_turn, to_turn=snap.turn)
        cont = ContinueRecord(
            commit=current_commit(),
            agent=agent.name,
            config=config,
            cold_restart=agent.name in STATEFUL_AGENTS,
            from_step=state.next_step,
            turn=snap.turn,
        )
        header = state.header
        prior_steps = state.steps
        recorder = Recorder.resume(out, cont, gap=gap)
    else:
        agent.reset(seed)
        attach = getattr(agent, "attach_run", None)
        if attach is not None:
            attach(Path(out))  # lets an agent keep files next to the run file
        snap = env.reset(scenario, seed)
        config = agent.config() if hasattr(agent, "config") else {}
        header = RunHeader(
            backend=backend, scenario=scenario, seed=seed, agent=agent.name, config=config
        )
        recorder = Recorder(out, header)

    observe = getattr(agent, "observe_result", None)
    reason = "done"
    records: list[StepRecord] = []
    overhead = None
    last, repeats = None, 0  # the action sent and how many times in a row this turn
    turn_steps = 0  # steps taken in the current turn
    with recorder as rec:
        for _ in range(max_steps):
            if snap.done:
                break
            start = time.perf_counter()
            forced = steps_per_turn is not None and turn_steps >= steps_per_turn - 1
            if forced:
                event = {"type": FORCED_END_TURN, "steps": turn_steps + 1}
                decision = Decision(
                    EndTurn(),
                    f"runner: turn still open after {turn_steps} steps; ending it",
                    events=(event,),
                )
                nxt, result = env.force_end_turn()
            else:
                decision = agent.act(snap)
                if stuck_limit and repeats >= stuck_limit and decision.action == last:
                    decision = Decision(
                        EndTurn(),
                        f"runner: same action sent {repeats} times this turn; ending turn",
                    )
                    repeats = 0
                nxt, result = env.step(decision.action)
            elapsed = (time.perf_counter() - start) * 1000
            records.append(
                rec.record(
                    snap,
                    decision.action,
                    result,
                    decision.reasoning,
                    elapsed,
                    decision.usage,
                    decision.events,
                )
            )
            # Counted whether or not the game accepted it: an order the game takes but that
            # changes nothing (a fortify that doesn't stick) loops just like a refused one.
            if result.turn_ended:
                last, repeats, turn_steps = None, 0, 0
            else:
                turn_steps += 1
                if decision.action == last:
                    repeats += 1
                else:
                    last, repeats = decision.action, 1
            if observe is not None and not forced:  # the agent did not choose a forced end
                observe(decision, result, nxt)
            snap = nxt
        else:
            if not snap.done:
                reason = "step_limit"
        # A game that ended on its own says how, where the backend can tell (a live defeat).
        get_outcome = getattr(env, "outcome", None)
        outcome = get_outcome() if snap.done and get_outcome is not None else None
        end_game = getattr(agent, "end_game", None)
        if end_game is not None:
            # Agents that learn between games see the finished run before its footer is written,
            # and report what the learning cost so the run's total does too.
            footer = RunFooter(final_snapshot=snap, steps=rec.steps, reason=reason, outcome=outcome)
            overhead = end_game(Run(header=header, steps=[*prior_steps, *records], footer=footer))
        rec.close(snap, reason=reason, overhead_usage=overhead, outcome=outcome)
    return compute_metrics(load_run(out))


def run_episodes(
    env: CivEnv,
    agent: Agent,
    out_dir: str | Path,
    *,
    backend: str,
    stem: str,
    scenario: str = "default",
    seeds: Sequence[int] = (0,),
    max_steps: int = 100_000,
    steps_per_turn: int | None = None,
) -> list[RunMetrics]:
    """Play one game per seed in order with the same agent object, writing ``<stem>-ep<N>.jsonl``.

    The agent is not rebuilt between games, so anything it keeps (a reflection memory, a skill
    library) carries from one episode to the next. Repeat a seed to give it the same game again.
    """
    results = []
    for n, seed in enumerate(seeds, 1):
        path = Path(out_dir) / f"{stem}-ep{n}.jsonl"
        results.append(
            run_game(
                env,
                agent,
                path,
                backend=backend,
                scenario=scenario,
                seed=seed,
                max_steps=max_steps,
                steps_per_turn=steps_per_turn,
            )
        )
    return results
