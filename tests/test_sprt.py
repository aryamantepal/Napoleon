"""The SPRT's math: properties of the LLR and the constrained MLE, calibration by simulation,
and the report replay that the gate trusts."""

import math
import random

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from napoleon.sprt import (
    SCORES,
    SPRT,
    GameRow,
    SideInfo,
    SPRTReport,
    SPRTSettings,
    bounds,
    elo_of,
    estimate,
    expected_score,
    llr,
    los,
    mle,
    outcome,
    replay_report,
    summarize,
)

counts = st.integers(min_value=0, max_value=60)
elos = st.floats(min_value=-400, max_value=400, allow_nan=False)
scores = st.floats(min_value=0.02, max_value=0.98)
errors = st.floats(min_value=0.01, max_value=0.3)


def hypotheses():
    return st.tuples(elos, st.floats(min_value=5, max_value=300)).map(lambda t: (t[0], t[0] + t[1]))


@given(elos)
def test_expected_score_and_elo_are_inverse(e):
    assert 0 < expected_score(e) < 1
    assert elo_of(expected_score(e)) == pytest.approx(e, abs=1e-6)


def test_elo_of_the_ends_is_infinite():
    assert elo_of(0.0) == -math.inf and elo_of(1.0) == math.inf and elo_of(0.5) == 0


@given(errors, errors)
def test_bounds_bracket_zero(a, b):
    lo, hi = bounds(a, b)
    assert lo < 0 < hi


@pytest.mark.parametrize("a,b", [(0, 0.1), (0.1, 1), (0.6, 0.5), (-0.1, 0.1)])
def test_bad_error_rates_are_refused(a, b):
    with pytest.raises(ValueError):
        bounds(a, b)


@given(counts, counts, counts, scores)
def test_mle_is_a_distribution_with_the_required_score(w, d, lo, s):
    p = mle((w, d, lo), s)
    assert all(x > 0 for x in p)
    assert sum(p) == pytest.approx(1.0, abs=1e-9)
    assert sum(pi * x for pi, x in zip(p, SCORES, strict=True)) == pytest.approx(s, abs=1e-7)


@given(counts, counts, counts, scores, st.floats(min_value=0.0, max_value=1.0))
def test_mle_beats_every_other_distribution_with_that_score(w, d, lo, s, u):
    """Any (pW, pD, pL) with expected score s is pW = s - pD/2, pL = 1 - s - pD/2 for some
    pD in [0, 1 - |2s - 1|]; none explains the counts better than the MLE does."""
    n = [max(c, 1e-3) for c in (w, d, lo)]
    best = mle((w, d, lo), s)
    pd = u * (1 - abs(2 * s - 1))
    other = (s - pd / 2, pd, 1 - s - pd / 2)
    assume(all(x > 1e-12 for x in other))

    def loglik(p):
        return sum(ni * math.log(pi) for ni, pi in zip(n, p, strict=True))

    assert loglik(best) >= loglik(other) - 1e-6


@given(counts, counts, counts, hypotheses())
def test_llr_is_finite_and_antisymmetric_in_the_hypotheses(w, d, lo, h):
    e0, e1 = h
    value = llr(w, d, lo, e0, e1)
    assert math.isfinite(value)
    assert llr(w, d, lo, e1, e0) == pytest.approx(-value, abs=1e-6)


@given(counts, counts, counts, hypotheses())
def test_llr_mirror_symmetry(w, d, lo, h):
    """Swapping wins with losses and negating both hypotheses is the same test seen from the
    other player."""
    e0, e1 = h
    assert llr(w, d, lo, e0, e1) == pytest.approx(llr(lo, d, w, -e0, -e1), rel=1e-6, abs=1e-6)


@given(counts, counts, counts, hypotheses())
def test_a_win_never_lowers_the_llr_and_a_loss_never_raises_it(w, d, lo, h):
    e0, e1 = h
    base = llr(w, d, lo, e0, e1)
    assert llr(w + 1, d, lo, e0, e1) >= base - 1e-9
    assert llr(w, d, lo + 1, e0, e1) <= base + 1e-9


@given(counts, counts, counts, elos)
def test_equal_hypotheses_give_no_evidence(w, d, lo, e):
    assert llr(w, d, lo, e, e) == pytest.approx(0.0, abs=1e-9)


def test_no_games_no_evidence():
    assert llr(0, 0, 0, 0, 100) == 0.0
    assert SPRT(0, 100).decision is None


@given(st.integers(-50, 50), st.integers(-50, 50))
def test_outcome_follows_the_scores(a, b):
    o = outcome(a, b)
    assert (o == "win") == (a > b) and (o == "loss") == (a < b) and (o == "draw") == (a == b)


@given(counts, counts)
def test_los_is_a_probability_and_symmetric(w, lo):
    assert 0 <= los(w, lo) <= 1
    assert los(w, lo) == pytest.approx(1 - los(lo, w))


@given(counts, counts, counts)
def test_estimate_interval_contains_the_estimate(w, d, lo):
    est = estimate(w, d, lo)
    if w + d + lo == 0:
        assert est is None
        return
    assert est is not None
    elo, low, high = est
    assert low <= elo <= high


def test_sprt_rejects_inverted_hypotheses():
    with pytest.raises(ValueError):
        SPRT(10, 10)
    with pytest.raises(ValueError):
        SPRT(10, 0)


def test_identical_players_pass_non_regression_and_fail_gainer_quickly():
    """All draws (the same behaviour twice) is evidence of no difference: a gainer test
    accepts H0 and a non-regression test accepts H1, each within a few games."""
    gain, keep = SPRT(0, 200, 0.1, 0.1), SPRT(-200, 0, 0.1, 0.1)
    for _ in range(4):
        gain.add("draw")
        keep.add("draw")
    assert gain.decision == "H0" and keep.decision == "H1"


def _simulate(true_elo, e0, e1, alpha, beta, draw, trials, seed):
    rng = random.Random(seed)
    s = expected_score(true_elo)
    pw, pl = s - draw / 2, 1 - s - draw / 2
    accepted = {"H0": 0, "H1": 0}
    games = 0
    for _ in range(trials):
        t = SPRT(e0, e1, alpha, beta)
        while t.decision is None:
            u = rng.random()
            t.add("win" if u < pw else "loss" if u < pw + pl else "draw")
        accepted[t.decision] += 1
        games += t.games
    return accepted["H0"] / trials, accepted["H1"] / trials, games / trials


@pytest.mark.parametrize("draw", [0.0, 0.3])
def test_error_rates_are_near_nominal_by_simulation(draw):
    """Monte Carlo (fixed seed, so deterministic): with H0 true the test accepts H1 about
    alpha of the time, with H1 true it accepts H0 about beta of the time. Wald's bounds are
    approximate, so allow 3 points of slack over the nominal 10%; the average game count is
    the reason to use a sequential test at all (a fixed test needs several times more)."""
    trials = 600
    _, false_h1, n0 = _simulate(0, 0, 200, 0.1, 0.1, draw, trials, seed=1)
    false_h0, _, n1 = _simulate(200, 0, 200, 0.1, 0.1, draw, trials, seed=2)
    assert false_h1 <= 0.13 and false_h0 <= 0.13
    assert n0 < 25 and n1 < 25


# Reports --------------------------------------------------------------------------------


def _side(name="greedy"):
    return SideInfo(probe=name, agent=name, fingerprint="f" * 16)


def _report(results, e0=0.0, e1=200.0, a=0.1, b=0.1, max_games=50):
    test = SPRT(e0, e1, a, b)
    rows = []
    for i, (sc_new, sc_base) in enumerate(results, 1):
        test.add(outcome(sc_new, sc_base))
        rows.append(
            GameRow(
                game=i,
                scenario="default",
                seed=i,
                base_score=sc_base,
                new_score=sc_new,
                outcome=outcome(sc_new, sc_base),
                llr=round(test.llr, 6),
            )
        )
        if test.decision is not None:
            break
    return SPRTReport(
        created_at="now",
        new=_side(),
        base=_side("random"),
        test=SPRTSettings(
            kind="gainer",
            elo0=e0,
            elo1=e1,
            alpha=a,
            beta=b,
            lower=test.lower,
            upper=test.upper,
            max_games=max_games,
        ),
        results=rows,
        summary=summarize(test, finished=test.decision is not None or len(rows) >= max_games),
    )


pairs = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=40)


@given(pairs)
def test_an_honest_report_replays_cleanly(results):
    assert replay_report(_report(results)) == []


@given(pairs, st.data())
def test_any_edited_outcome_or_score_is_caught(results, data):
    report = _report(results)
    i = data.draw(st.integers(0, len(report.results) - 1))
    row = report.results[i]
    field = data.draw(st.sampled_from(["outcome", "new_score", "llr"]))
    if field == "outcome":
        new = data.draw(st.sampled_from([o for o in ("win", "draw", "loss") if o != row.outcome]))
        report.results[i] = row.model_copy(update={"outcome": new})
    elif field == "new_score":
        delta = data.draw(st.sampled_from([-7, 7]))
        report.results[i] = row.model_copy(update={"new_score": row.new_score + delta})
        assume(outcome(row.new_score + delta, row.base_score) != row.outcome)
    else:
        report.results[i] = row.model_copy(update={"llr": row.llr + 0.5})
    assert replay_report(report) != []


def test_a_claimed_decision_the_games_do_not_support_is_caught():
    report = _report([(1, 1), (2, 1)])
    assert report.summary.decision is None
    forged = report.model_copy(
        update={"summary": report.summary.model_copy(update={"decision": "H1"})}
    )
    assert any("decision" in p for p in replay_report(forged))


def test_games_after_the_decision_are_caught():
    report = _report([(3, 0)] * 30)
    assert report.summary.decision == "H1"
    extra = report.results[-1].model_copy(update={"game": len(report.results) + 1})
    report.results.append(extra)
    assert any("after the test decided" in p for p in replay_report(report))
