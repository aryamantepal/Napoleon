"""Sequential probability ratio test (SPRT) on paired games, as chess engines test patches.

A game of a match is one ``(scenario, seed)`` that both players play: the new agent wins if
its final score is higher than the base agent's on that game, loses if lower, and draws on a
tie. Playing the same games removes most of the map's luck from the comparison. The win rate
is the expected score ``s = P(win) + P(draw) / 2``, read on the logistic Elo scale
``s = 1 / (1 + 10 ** (-elo / 400))``.

The test is Wald's SPRT in its generalized form (GSPRT) for three outcomes. H0 says the Elo
difference is ``elo0``, H1 says it is ``elo1`` (``elo1 > elo0``). After each game the
log-likelihood ratio (LLR) compares the most likely win/draw/loss distribution whose expected
score is ``S(elo1)`` with the most likely one whose expected score is ``S(elo0)``, given the
counts so far. The test stops for H1 once ``LLR >= log((1 - beta) / alpha)`` and for H0 once
``LLR <= log(beta / (1 - alpha))``, so it falsely accepts H1 with probability about ``alpha``
when H0 holds, and falsely accepts H0 with probability about ``beta`` when H1 holds, using on
average far fewer games than a fixed-size test with the same errors.

The math is pure and has no game code, so it is checked on its own (``tests/test_sprt.py``);
``napoleon.match`` plays the games and ``napoleon.gate`` decides what a pull request needs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal["win", "draw", "loss"]
Decision = Literal["H0", "H1"]
Kind = Literal["gainer", "non-regression", "ablation"]

# The score of a win, a draw and a loss, in the order counts are kept.
SCORES = (1.0, 0.5, 0.0)
# An empty outcome class counts as this many games inside the maximum-likelihood step only,
# so a run of all wins (or all draws) gives a finite LLR. It changes the LLR by far less
# than one game does.
EPSILON = 1e-3
_BISECTIONS = 200


def expected_score(elo: float) -> float:
    """The logistic expected score of a player ``elo`` points stronger."""
    return 1.0 / (1.0 + math.pow(10.0, -elo / 400.0))


def elo_of(score: float) -> float:
    """The Elo difference whose expected score is ``score``; infinite at 0 and 1."""
    if score <= 0.0:
        return -math.inf
    if score >= 1.0:
        return math.inf
    return -400.0 * math.log10(1.0 / score - 1.0)


def bounds(alpha: float, beta: float) -> tuple[float, float]:
    """Wald's stopping bounds ``(lower, upper)`` on the LLR for error rates alpha and beta."""
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0 and alpha + beta < 1.0):
        raise ValueError(f"need 0 < alpha, beta and alpha + beta < 1; got {alpha}, {beta}")
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def outcome(new_score: float, base_score: float) -> Outcome:
    """The new agent's result on one paired game."""
    if new_score > base_score:
        return "win"
    if new_score < base_score:
        return "loss"
    return "draw"


def mle(counts: Sequence[float], score: float) -> tuple[float, float, float]:
    """The win/draw/loss distribution with expected ``score`` that best explains ``counts``.

    Maximises ``sum n_i log p_i`` subject to ``sum p_i = 1`` and ``sum p_i x_i = score``. With
    a Lagrange multiplier ``t`` the solution is ``p_i = q_i / (1 + t (x_i - score))``, where
    ``q`` is the empirical distribution and ``t`` is the root of
    ``f(t) = sum q_i (x_i - score) / (1 + t (x_i - score))``. ``f`` is strictly decreasing on
    the interval where every denominator is positive, from +inf to -inf, so bisection finds
    the root. Empty classes are counted as ``EPSILON`` games so the root is interior.
    """
    if not 0.0 < score < 1.0:
        raise ValueError(f"score must be in (0, 1), got {score}")
    n = [max(float(c), EPSILON) for c in counts]
    total = sum(n)
    q = [c / total for c in n]
    d = [x - score for x in SCORES]  # d[0] > 0 > d[2]
    lo, hi = -1.0 / d[0], -1.0 / d[2]
    for _ in range(_BISECTIONS):
        mid = (lo + hi) / 2.0
        if mid in (lo, hi):  # the interval cannot shrink further
            break
        f = sum(qi * di / (1.0 + mid * di) for qi, di in zip(q, d, strict=True))
        if f > 0.0:
            lo = mid
        else:
            hi = mid
    t = (lo + hi) / 2.0
    p = [qi / (1.0 + t * di) for qi, di in zip(q, d, strict=True)]
    z = sum(p)
    return (p[0] / z, p[1] / z, p[2] / z)


def llr(wins: int, draws: int, losses: int, elo0: float, elo1: float) -> float:
    """The generalized log-likelihood ratio of H1 (``elo1``) against H0 (``elo0``)."""
    if wins + draws + losses == 0:
        return 0.0
    counts = (wins, draws, losses)
    p0 = mle(counts, expected_score(elo0))
    p1 = mle(counts, expected_score(elo1))
    n = [max(float(c), EPSILON) for c in counts]
    return sum(ni * math.log(a / b) for ni, a, b in zip(n, p1, p0, strict=True))


def los(wins: int, losses: int) -> float:
    """Likelihood of superiority: the chance the new agent is better, from wins and losses."""
    if wins + losses == 0:
        return 0.5
    return 0.5 * (1.0 + math.erf((wins - losses) / math.sqrt(2.0 * (wins + losses))))


def estimate(wins: int, draws: int, losses: int) -> tuple[float, float, float] | None:
    """The Elo estimate and its 95% interval ``(elo, low, high)`` from the mean score.

    Uses the normal approximation to the mean of the per-game scores; ``None`` with no games.
    Infinite ends mean the data cannot bound them (all wins, all losses)."""
    n = wins + draws + losses
    if n == 0:
        return None
    s = (wins + 0.5 * draws) / n
    var = (wins * (1.0 - s) ** 2 + draws * (0.5 - s) ** 2 + losses * s**2) / n
    se = math.sqrt(var / n)
    return elo_of(s), elo_of(s - 1.96 * se), elo_of(s + 1.96 * se)


@dataclass
class SPRT:
    """The running test. Add outcomes until ``decision`` is not ``None``."""

    elo0: float
    elo1: float
    alpha: float = 0.05
    beta: float = 0.05
    wins: int = 0
    draws: int = 0
    losses: int = 0

    def __post_init__(self) -> None:
        if not self.elo1 > self.elo0:
            raise ValueError(f"need elo1 > elo0; got elo0={self.elo0}, elo1={self.elo1}")
        self.lower, self.upper = bounds(self.alpha, self.beta)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def llr(self) -> float:
        return llr(self.wins, self.draws, self.losses, self.elo0, self.elo1)

    @property
    def decision(self) -> Decision | None:
        value = self.llr
        if value >= self.upper:
            return "H1"
        if value <= self.lower:
            return "H0"
        return None

    def add(self, result: Outcome) -> None:
        if result == "win":
            self.wins += 1
        elif result == "draw":
            self.draws += 1
        elif result == "loss":
            self.losses += 1
        else:
            raise ValueError(f"unknown outcome {result!r}")


# Reports -----------------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SideInfo(_Model):
    """One player of a match: a probe (an agent plus `napoleon run` flags) at some code."""

    probe: str
    agent: str
    args: list[str] = Field(default_factory=list)
    fingerprint: str
    ref: str | None = None  # git ref the side ran at; None means the report's own commit
    commit: str | None = None


class SPRTSettings(_Model):
    kind: Kind
    elo0: float
    elo1: float
    alpha: float
    beta: float
    lower: float
    upper: float
    max_games: int


class GameRow(_Model):
    game: int  # 1-based, in the order the test counted them
    scenario: str
    seed: int
    base_score: int
    new_score: int
    outcome: Outcome
    llr: float
    # Why each side's game ended: turn_limit, victory or step_limit ("done" in older reports),
    # the turns it completed, and how many of those the runner ended because the agent used
    # the turn's step budget (each absent in older reports).
    base_ended: str | None = None
    new_ended: str | None = None
    base_turns: int | None = None
    new_turns: int | None = None
    base_forced: int | None = None
    new_forced: int | None = None


class Summary(_Model):
    games: int
    wins: int
    draws: int
    losses: int
    llr: float
    decision: Decision | None  # None: stopped at max_games, or not finished
    finished: bool
    elo: float | None = None
    elo_low: float | None = None
    elo_high: float | None = None
    los: float


class SPRTReport(_Model):
    format: Literal["napoleon-sprt"] = "napoleon-sprt"
    version: Literal[1] = 1
    created_at: str
    commit: str | None = None
    dirty: bool = False
    new: SideInfo
    base: SideInfo
    model: dict[str, object] = Field(default_factory=dict)  # the LLM settings, if any
    games: dict[str, object] = Field(default_factory=dict)  # scenarios, first seed, turns
    test: SPRTSettings
    results: list[GameRow] = Field(default_factory=list)
    summary: Summary


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def summarize(test: SPRT, finished: bool) -> Summary:
    est = estimate(test.wins, test.draws, test.losses)
    elo, low, high = (None, None, None) if est is None else tuple(_finite(v) for v in est)
    return Summary(
        games=test.games,
        wins=test.wins,
        draws=test.draws,
        losses=test.losses,
        llr=round(test.llr, 6),
        decision=test.decision,
        finished=finished,
        elo=None if elo is None else round(elo, 2) + 0.0,  # + 0.0 turns -0.0 into 0.0
        elo_low=None if low is None else round(low, 2) + 0.0,
        elo_high=None if high is None else round(high, 2) + 0.0,
        los=round(los(test.wins, test.losses), 6),
    )


def replay_report(report: SPRTReport) -> list[str]:
    """Recompute the test from the report's games; list every way the report disagrees.

    A report is consistent when its bounds follow from alpha and beta, every row's outcome
    follows from the two scores, every row's LLR is the LLR after that game, the test stopped
    at the first game whose LLR crossed a bound (and played no game after it), and the summary
    matches the replay. An empty list means the report is consistent."""
    problems: list[str] = []
    t = report.test
    try:
        test = SPRT(t.elo0, t.elo1, t.alpha, t.beta)
    except ValueError as exc:
        return [f"invalid test parameters: {exc}"]
    if not (math.isclose(test.lower, t.lower) and math.isclose(test.upper, t.upper)):
        problems.append("bounds do not follow from alpha and beta")
    if len(report.results) > t.max_games:
        problems.append(f"{len(report.results)} games recorded but max_games is {t.max_games}")
    decided_at: int | None = None
    for i, row in enumerate(report.results, 1):
        if row.game != i:
            problems.append(f"row {i} is numbered {row.game}")
        if decided_at is not None:
            problems.append(f"game {i} was played after the test decided at game {decided_at}")
            break
        expect = outcome(row.new_score, row.base_score)
        if row.outcome != expect:
            problems.append(f"game {i}: scores give {expect}, row says {row.outcome}")
        test.add(expect)
        if not math.isclose(row.llr, test.llr, rel_tol=1e-6, abs_tol=1e-6):
            problems.append(f"game {i}: LLR is {test.llr:.6f}, row says {row.llr}")
        if test.decision is not None:
            decided_at = i
    s = report.summary
    replayed = (test.games, test.wins, test.draws, test.losses, test.decision)
    claimed = (s.games, s.wins, s.draws, s.losses, s.decision)
    if replayed != claimed:
        problems.append(f"summary says (games, W, D, L, decision) = {claimed}, replay {replayed}")
    if not math.isclose(s.llr, test.llr, rel_tol=1e-6, abs_tol=1e-6):
        problems.append(f"summary LLR is {s.llr}, replay gives {test.llr:.6f}")
    if s.decision is None and s.finished and test.games < t.max_games:
        problems.append("finished without a decision before max_games")
    return problems
