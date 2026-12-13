"""Play two agents on the same fake games and run an SPRT on the results (``napoleon sprt``).

Each side is a probe (``napoleon.probes``): an agent plus `napoleon run` flags. The base side
can run at another git ref (``--base-ref``), in a temporary worktree and a subprocess, which is
how a change to an agent's code is tested against the code it replaces. Games are taken in a
fixed order, alternating scenarios on each seed, and counted in that order however many run
in parallel, so the sequential test sees the same sequence on every run. The report is
rewritten after every counted game, and finished run files are reused on ``--resume``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from napoleon.probes import Probe, fingerprint
from napoleon.runner import FORCED_END_TURN
from napoleon.sprt import (
    SPRT,
    GameRow,
    Kind,
    SideInfo,
    SPRTReport,
    SPRTSettings,
    outcome,
    summarize,
)

# The model settings a match passes to both sides. Everything else that changes behaviour
# belongs to the probe, so the fingerprint in the report is the behaviour that was tested.
CLIENT_OPTIONS = (
    ("model", "--model"),
    ("base_url", "--base-url"),
    ("api_key_env", "--api-key-env"),
    ("temperature", "--temperature"),
    ("price_in", "--price-in"),
    ("price_out", "--price-out"),
)
CLIENT_SWITCHES = (("no_think", "--no-think"), ("json_mode", "--json-mode"))
# The default step budget per turn. An LLM agent can spend dozens of steps on one turn, or loop
# on one refused action. A game cut off by the step cap is scored before it ends, so the budget
# is per turn: a turn still open after it is ended by the runner, and the game goes on.
STEPS_PER_TURN = 50


def schedule(scenarios: Sequence[str], seed: int, games: int) -> list[tuple[str, int]]:
    """Game ``i`` (0-based) plays ``scenarios[i % k]`` on seed ``seed + i // k``."""
    k = len(scenarios)
    return [(scenarios[i % k], seed + i // k) for i in range(games)]


def client_flags(args: argparse.Namespace) -> list[str]:
    """The model settings in ``args`` as `napoleon run` flags."""
    flags: list[str] = []
    for attr, flag in CLIENT_OPTIONS:
        value = getattr(args, attr, None)
        if value is not None:
            flags += [flag, str(value)]
    for attr, flag in CLIENT_SWITCHES:
        if getattr(args, attr, False):
            flags.append(flag)
    return flags


class Finish(NamedTuple):
    """How one side's game ended: its final score, why it ended (``turn_limit``, ``victory``,
    ``defeat``, ``step_limit``, or ``cut off`` for a run file with no footer), the turns it
    completed and how many of them the runner ended because the agent used the turn's step
    budget."""

    score: int
    ended: str
    turns: int | None
    forced: int | None = None


def _finished(path: Path) -> Finish | None:
    """How the game in a finished run file ended, or ``None`` if it is not finished."""
    from napoleon.metrics import compute_metrics
    from napoleon.recording import load_run

    try:
        run = load_run(path)
    except (OSError, ValueError):
        return None
    if run.footer is None:
        return None
    final = run.footer.final_snapshot
    ended = run.footer.reason
    if ended == "done":  # the game said it was over: past its last turn, or won or lost before it
        if (run.footer.outcome or "").startswith("defeat"):
            ended = "defeat"
        else:
            ended = "turn_limit" if final.turn > final.max_turns else "victory"
    forced = sum(any(e.get("type") == FORCED_END_TURN for e in s.agent_events) for s in run.steps)
    return Finish(compute_metrics(run).final_score, ended, final.turn - 1, forced)


@dataclass(frozen=True)
class GameSettings:
    turns: int
    max_steps: int
    steps_per_turn: int = STEPS_PER_TURN


def game_settings(
    new: Probe,
    base: Probe,
    turns: int | None = None,
    max_steps: int | None = None,
    steps_per_turn: int | None = None,
) -> GameSettings:
    """A match's game length: by default the longer of the two probes' own lengths (a change
    that shows only late needs the length its probe was given), and a step cap that every turn
    fits in, since the runner ends a turn once it has used its ``steps_per_turn``."""
    turns = turns if turns is not None else max(new.game_turns, base.game_turns)
    per_turn = steps_per_turn if steps_per_turn is not None else STEPS_PER_TURN
    return GameSettings(turns, max_steps if max_steps is not None else per_turn * turns, per_turn)


class LocalSide:
    """A probe played by the code that is imported, one fresh agent per game."""

    def __init__(self, probe: Probe, client_args: list[str]) -> None:
        self.probe = probe
        self.client_args = client_args
        self.ref: str | None = None
        self.commit: str | None = None

    def fingerprint(self) -> str:
        return fingerprint(self.probe)

    def play(self, scenario: str, seed: int, out: Path, game: GameSettings) -> Finish:
        from napoleon.cli import build_agent, build_parser
        from napoleon.env import CivEnv
        from napoleon.fake import FakeCivGame
        from napoleon.runner import run_game

        args = build_parser().parse_args(
            ["run", "--agent", self.probe.agent, *self.probe.args, *self.client_args]
        )
        args.memory = out.with_suffix(".memory.jsonl")
        args.skills = out.with_suffix(".skills.json")
        for f in (args.memory, args.skills):
            f.unlink(missing_ok=True)  # every game starts with nothing learned
        agent = build_agent(args)
        env = CivEnv(FakeCivGame(max_turns=game.turns))
        metrics = run_game(
            env,
            agent,
            out,
            backend="fake",
            scenario=scenario,
            seed=seed,
            max_steps=game.max_steps,
            steps_per_turn=game.steps_per_turn,
        )
        return _finished(out) or Finish(metrics.final_score, "cut off", None)


class RefSide:
    """A probe played by the code at a git ref, from a worktree, one subprocess per game."""

    def __init__(self, probe: Probe, client_args: list[str], ref: str, repo: Path) -> None:
        self.probe = probe
        self.client_args = client_args
        self.ref = ref
        self.repo = repo
        self.commit = _git(repo, "rev-parse", ref)
        self._tmp = Path(tempfile.mkdtemp(prefix="napoleon-base-"))
        self.tree = self._tmp / "src-tree"
        _git(repo, "worktree", "add", "--detach", str(self.tree), self.commit)
        # Code from before the per-turn budget has no flag for it, and plays without one.
        cli = self.tree / "src" / "napoleon" / "cli.py"
        self.per_turn = cli.exists() and '"--steps-per-turn"' in cli.read_text(encoding="utf-8")

    def close(self) -> None:
        subprocess.run(
            ["git", "-C", str(self.repo), "worktree", "remove", "--force", str(self.tree)],
            capture_output=True,
            check=False,
        )
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _env(self) -> dict[str, str]:
        return {**os.environ, "PYTHONPATH": str(self.tree / "src")}

    def fingerprint(self) -> str | None:
        """The probe's fingerprint at the ref, or ``None`` if the ref predates fingerprints."""
        code = (
            "import sys\n"
            "from napoleon.probes import fingerprint, get_probe\n"
            "print(fingerprint(get_probe(sys.argv[1])))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code, self.probe.name],
            cwd=self.tree,
            env=self._env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.strip().splitlines()[-1]

    def play(self, scenario: str, seed: int, out: Path, game: GameSettings) -> Finish:
        out = out.resolve()
        for suffix in (".memory.jsonl", ".skills.json"):
            out.with_suffix(suffix).unlink(missing_ok=True)
        cmd = [
            sys.executable, "-m", "napoleon.cli", "run",
            "--agent", self.probe.agent, *self.probe.args, *self.client_args,
            "--scenario", scenario, "--seed", str(seed),
            "--turns", str(game.turns), "--max-steps", str(game.max_steps),
            *(["--steps-per-turn", str(game.steps_per_turn)] if self.per_turn else []),
            "--out", str(out),
            "--memory", str(out.with_suffix(".memory.jsonl")),
            "--skills", str(out.with_suffix(".skills.json")),
        ]  # fmt: skip
        proc = subprocess.run(
            cmd, cwd=self.tree, env=self._env(), capture_output=True, text=True, check=False
        )
        found = _finished(out)
        if found is None:
            tail = (proc.stderr or proc.stdout).strip()[-500:]
            raise RuntimeError(f"base game {scenario} seed {seed} at {self.ref} failed: {tail}")
        return found


Side = LocalSide | RefSide


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _head(repo: Path) -> tuple[str | None, bool]:
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain", "--untracked-files=no"))
    except RuntimeError:
        return None, False
    return commit, dirty


def _side_info(side: Side, fp: str | None) -> SideInfo:
    return SideInfo(
        probe=side.probe.name,
        agent=side.probe.agent,
        args=list(side.probe.args),
        fingerprint=fp or "",
        ref=side.ref,
        commit=side.commit,
    )


def _claim_runs_dir(
    runs_dir: Path,
    new: SideInfo,
    base: SideInfo,
    scenarios: Sequence[str],
    seed: int,
    game: GameSettings,
    resume: bool,
) -> None:
    """Record who plays in ``runs_dir``; refuse to resume games another build played."""
    stamp = {
        "new": [new.probe, new.fingerprint],
        "base": [base.probe, base.fingerprint, base.commit],
        "scenarios": list(scenarios),
        "seed": seed,
        "turns": game.turns,
        "max_steps": game.max_steps,
        "steps_per_turn": game.steps_per_turn,
    }
    path = runs_dir / "match.json"
    if resume and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != stamp:
            raise ValueError(
                f"{runs_dir} holds games played by other code or settings ({old}); "
                "use another --runs directory or drop --resume"
            )
    runs_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")


def _write(report: SPRTReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_match(
    new: Side,
    base: Side,
    test: SPRT,
    *,
    kind: Kind,
    scenarios: Sequence[str],
    seed: int,
    game: GameSettings,
    max_games: int,
    runs_dir: Path,
    report_path: Path,
    model: dict[str, object] | None = None,
    workers: int = 1,
    resume: bool = False,
    repo: Path = Path("."),
    on_game: Callable[[GameRow], None] | None = None,
) -> SPRTReport:
    """Play paired games until the test decides or ``max_games`` are counted."""
    commit, dirty = _head(repo)
    info_new = _side_info(new, new.fingerprint())
    info_base = _side_info(base, base.fingerprint())
    _claim_runs_dir(runs_dir, info_new, info_base, scenarios, seed, game, resume)
    plan = schedule(scenarios, seed, max_games)
    rows: list[GameRow] = []
    created = datetime.now(UTC).isoformat()

    def report(finished: bool) -> SPRTReport:
        return SPRTReport(
            created_at=created,
            commit=commit,
            dirty=dirty,
            new=info_new,
            base=info_base,
            model=model or {},
            games={
                "scenarios": list(scenarios),
                "seed": seed,
                "turns": game.turns,
                "max_steps": game.max_steps,
                "steps_per_turn": game.steps_per_turn,
            },
            test=SPRTSettings(
                kind=kind,
                elo0=test.elo0,
                elo1=test.elo1,
                alpha=test.alpha,
                beta=test.beta,
                lower=test.lower,
                upper=test.upper,
                max_games=max_games,
            ),
            results=rows,
            summary=summarize(test, finished),
        )

    def one(side: Side, label: str, scenario: str, seed_: int) -> Finish:
        out = runs_dir / label / f"{scenario}-seed{seed_}.jsonl"
        if resume and (found := _finished(out)) is not None:
            return found
        out.parent.mkdir(parents=True, exist_ok=True)
        return side.play(scenario, seed_, out, game)

    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        pending: dict[int, tuple[Future[Finish], Future[Finish]]] = {}
        nxt = 0  # next game to submit
        for i, (scenario, seed_) in enumerate(plan):
            # Keep about `workers` games in flight; both sides of a game count as one each.
            while nxt < len(plan) and len(pending) * 2 < max(2, workers) and not stop.is_set():
                sc, sd = plan[nxt]
                pending[nxt] = (
                    pool.submit(one, base, "base", sc, sd),
                    pool.submit(one, new, "new", sc, sd),
                )
                nxt += 1
            fb, fn = pending.pop(i)
            try:
                b_end, n_end = fb.result(), fn.result()
            except BaseException:
                stop.set()
                for b, n in pending.values():
                    b.cancel()
                    n.cancel()
                _write(report(False), report_path)
                raise
            test.add(outcome(n_end.score, b_end.score))
            row = GameRow(
                game=i + 1,
                scenario=scenario,
                seed=seed_,
                base_score=b_end.score,
                new_score=n_end.score,
                outcome=outcome(n_end.score, b_end.score),
                llr=round(test.llr, 6),
                base_ended=b_end.ended,
                new_ended=n_end.ended,
                base_turns=b_end.turns,
                new_turns=n_end.turns,
                base_forced=b_end.forced,
                new_forced=n_end.forced,
            )
            rows.append(row)
            if on_game:
                on_game(row)
            if test.decision is not None:
                stop.set()
                for b, n in pending.values():
                    b.cancel()
                    n.cancel()
                break
            _write(report(False), report_path)
    final = report(True)
    _write(final, report_path)
    return final


def default_report_path(new: str, base: str, ref: str | None) -> Path:
    tag = f"{new}--vs--{base}" + (f"@{ref}" if ref else "")
    return Path("sprt/reports") / (re.sub(r"[^A-Za-z0-9+._@-]", "_", tag) + ".json")
