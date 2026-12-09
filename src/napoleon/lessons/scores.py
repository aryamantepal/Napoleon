"""The score log: one line per game, keyed by the library version the game played with.

A version stays only if its games don't score worse than its parent's. With a few games a
day the noise is large, so ``judge`` reports the gap, its standard error and the game counts,
and says "undecided" rather than guess when there are too few games.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev

from pydantic import BaseModel, ConfigDict, Field

from napoleon.lessons.library import LessonLibrary, LibraryError
from napoleon.lessons.review import score_at
from napoleon.recording import Run


class ScoreEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    version: str
    run_file: str
    backend: str
    scenario: str
    agent: str
    first_turn: int
    final_turn: int
    final_score: int
    end_reason: str
    score_at: dict[int, int]
    logged_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def run_version(run: Run) -> str | None:
    lessons = run.header.config.get("lessons")
    return lessons.get("version") if isinstance(lessons, dict) else None


def entries(library: LessonLibrary) -> list[ScoreEntry]:
    path = library.root / "scores.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ScoreEntry.model_validate_json(line) for line in lines if line.strip()]


def log_run(
    library: LessonLibrary, run: Run, run_file: str | Path, version: str | None = None
) -> ScoreEntry:
    """Append ``run``'s scores at the fixed turns to the log, under ``version``, or under the
    version its header records. A run already in the log is refused."""
    recorded = run_version(run)
    if version is not None and recorded is not None and version != recorded:
        raise LibraryError(f"the run played with {recorded}, not {version}")
    name = version or recorded
    if name is None:
        raise LibraryError(
            "the run records no library version (it was not played with --lessons); "
            "pass --version, e.g. v0000 for a baseline game"
        )
    library.version(name)  # it must exist
    if any(e.run_id == run.header.run_id for e in entries(library)):
        raise LibraryError(f"run {run.header.run_id} is already in the score log")
    snaps = run.turn_snapshots()
    if not snaps:
        raise LibraryError("the run has no snapshots")
    entry = ScoreEntry(
        run_id=run.header.run_id,
        version=name,
        run_file=str(run_file),
        backend=run.header.backend,
        scenario=run.header.scenario,
        agent=run.header.agent,
        first_turn=snaps[0].turn,
        final_turn=snaps[-1].turn,
        final_score=snaps[-1].player.score,
        end_reason=run.footer.reason if run.footer is not None else "cut off",
        score_at=score_at(snaps),
    )
    path = library.root / "scores.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(entry.model_dump_json() + "\n")
    return entry


def comparable(
    log: list[ScoreEntry], names: tuple[str | None, ...], backend: str | None, scenario: str | None
) -> tuple[list[ScoreEntry], str | None]:
    """The games to compare, and the backend they are on. Fake-game and live scores are not
    comparable, so unless ``backend`` is given (``"all"`` pools them) only the backend of the
    most recently logged game of ``names`` is kept. ``scenario`` narrows further."""
    if backend is None:
        recent = [e for e in log if e.version in names]
        backend = recent[-1].backend if recent else None
    if backend == "all":
        backend = None
    keep = [
        e
        for e in log
        if (backend is None or e.backend == backend)
        and (scenario is None or e.scenario == scenario)
    ]
    return keep, backend


@dataclass(frozen=True)
class Summary:
    version: str
    turn: int
    n: int  # games that reached ``turn``
    games: int  # all games logged with this version
    mean: float | None
    sd: float | None

    @property
    def sem(self) -> float | None:
        return None if self.sd is None else self.sd / math.sqrt(self.n)


def summarize(log: list[ScoreEntry], version: str, turn: int) -> Summary:
    mine = [e for e in log if e.version == version]
    vals = [e.score_at[turn] for e in mine if turn in e.score_at]
    return Summary(
        version=version,
        turn=turn,
        n=len(vals),
        games=len(mine),
        mean=mean(vals) if vals else None,
        sd=stdev(vals) if len(vals) > 1 else None,
    )


@dataclass(frozen=True)
class Judgement:
    version: str
    parent: str | None
    turn: int
    verdict: str  # keep, revert or undecided
    reason: str
    this: Summary
    base: Summary | None
    diff: float | None = None
    se: float | None = None


def judge(
    library: LessonLibrary,
    version: str,
    *,
    turn: int = 100,
    min_games: int = 3,
    z: float = 1.0,
    scenario: str | None = None,
    backend: str | None = None,
) -> Judgement:
    """Keep or revert ``version`` by its games' mean score at ``turn`` against its parent's.

    Revert when the mean is lower by more than ``z`` standard errors of the difference
    (Welch). ``z`` defaults to 1, a deliberately loose bar: with few games a strict test would
    never revert anything, and a reverted lesson costs little. Undecided until both sides
    have ``min_games`` games that reached ``turn``. Only games on one backend are compared
    (see ``comparable``)."""
    v = library.version(version)
    # A rollback is judged against the version it undid; anything else against its parent.
    base_name = v.reverts or v.parent
    log, _ = comparable(entries(library), (version, base_name), backend, scenario)
    this = summarize(log, version, turn)
    if base_name is None:
        return Judgement(
            version, None, turn, "keep", "the empty library is the baseline", this, None
        )
    base = summarize(log, base_name, turn)
    if this.n < min_games or base.n < min_games:
        return Judgement(
            version,
            base_name,
            turn,
            "undecided",
            f"need {min_games} games reaching turn {turn} on each side; have {this.n} vs {base.n}",
            this,
            base,
        )
    assert this.mean is not None and base.mean is not None
    diff = this.mean - base.mean
    se = math.sqrt((this.sem or 0.0) ** 2 + (base.sem or 0.0) ** 2)
    worse = diff < -z * se if se > 0 else diff < 0
    verdict = "revert" if worse else "keep"
    reason = (
        f"mean at T{turn} {this.mean:.1f} vs {base.mean:.1f} ({diff:+.1f}, SE {se:.1f}, "
        f"n={this.n} vs {base.n})"
    )
    return Judgement(version, base_name, turn, verdict, reason, this, base, diff, se)


def status(
    library: LessonLibrary,
    turn: int = 100,
    scenario: str | None = None,
    min_games: int = 3,
    backend: str | None = None,
) -> dict:
    """Every version with its games and verdict, as plain data (for JSON or a table).

    Games are filtered to one backend, by default that of the latest logged game."""
    log, backend = comparable(
        entries(library), tuple(v.version for v in library.versions()), backend, scenario
    )
    rows = []
    for v in library.versions():
        j = judge(
            library, v.version, turn=turn, min_games=min_games, scenario=scenario, backend=backend
        )
        rows.append(
            {
                "version": v.version,
                "parent": v.parent,
                "reverts": v.reverts,
                "lessons": len(v.lessons),
                "note": v.note,
                "current": v.version == library.current,
                "games": j.this.games,
                "n_at_turn": j.this.n,
                "mean": j.this.mean,
                "sd": j.this.sd,
                "verdict": j.verdict,
                "reason": j.reason,
                "runs": [
                    {
                        "run_id": e.run_id,
                        "scenario": e.scenario,
                        "backend": e.backend,
                        "final_turn": e.final_turn,
                        "final_score": e.final_score,
                        "score_at": e.score_at,
                        "run_file": e.run_file,
                    }
                    for e in log
                    if e.version == v.version
                ],
            }
        )
    return {
        "turn": turn,
        "scenario": scenario,
        "backend": backend,
        "min_games": min_games,
        "versions": rows,
    }


def render_status(data: dict) -> str:
    turn = data["turn"]
    lines = [
        f"Score at turn {turn} per library version"
        + (f", backend {data['backend']}" if data["backend"] else "")
        + (f", scenario {data['scenario']}" if data["scenario"] else "")
        + ". Few games make these noisy: read the n and SD before the mean.",
        f"{'version':8} {'lessons':>7} {'games':>5} {'n@T':>4} {'mean':>7} {'sd':>6}  verdict",
    ]
    for r in data["versions"]:
        mean_s = f"{r['mean']:.1f}" if r["mean"] is not None else "-"
        sd_s = f"{r['sd']:.1f}" if r["sd"] is not None else "-"
        mark = "*" if r["current"] else " "
        lines.append(
            f"{r['version']}{mark:<3} {r['lessons']:>7} {r['games']:>5} {r['n_at_turn']:>4} "
            f"{mean_s:>7} {sd_s:>6}  {r['verdict']}: {r['reason']}"
        )
        for g in r["runs"]:
            lines.append(
                f"    {g['run_id']} {g['backend']}/{g['scenario']} T{g['final_turn']} "
                f"score {g['final_score']}  {g['run_file']}"
            )
    return "\n".join(lines) + "\n"
