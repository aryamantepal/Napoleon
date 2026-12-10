"""The behaviour gate's rules, on hand-built locks and reports."""

import json
import subprocess
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

import napoleon.gate as gate
from napoleon.gate import MAX_WIDTH, Waiver, base_lock, check, policy_problems, write_waiver
from napoleon.sprt import SPRT, GameRow, SideInfo, SPRTReport, SPRTSettings, outcome, summarize

BASE = {
    "engine": {"agent": "engine", "args": [], "fingerprint": "e0"},
    "greedy": {"agent": "greedy", "args": [], "fingerprint": "g0"},
    "direct": {"agent": "direct", "args": [], "fingerprint": "d0"},
    "direct+turn_log": {"agent": "direct", "args": ["--turn-log"], "fingerprint": "t0"},
}


def lock(**changes):
    out = {k: dict(v) for k, v in BASE.items()}
    for name, value in changes.items():
        name = name.replace("__", "+")
        if value is None:
            out.pop(name, None)
        else:
            out[name] = value
    return out


def report(
    new,
    new_fp,
    base,
    base_fp,
    *,
    kind="non-regression",
    games=(("draw",) * 6),
    e0=None,
    e1=None,
    a=0.1,
    b=0.1,
    ref=None,
):
    if e0 is None:
        e0, e1 = (-200.0, 0.0) if kind == "non-regression" else (0.0, 200.0)
    test = SPRT(e0, e1, a, b)
    rows = []
    score = {"win": (2, 1), "draw": (1, 1), "loss": (1, 2)}
    for i, o in enumerate(games, 1):
        n, bs = score[o]
        test.add(outcome(n, bs))
        rows.append(
            GameRow(
                game=i,
                scenario="default",
                seed=i,
                base_score=bs,
                new_score=n,
                outcome=o,
                llr=round(test.llr, 6),
            )
        )
        if test.decision is not None:
            break
    return SPRTReport(
        created_at="now",
        new=SideInfo(probe=new, agent=new.split("+")[0], fingerprint=new_fp),
        base=SideInfo(probe=base, agent=base.split("+")[0], fingerprint=base_fp, ref=ref),
        test=SPRTSettings(
            kind=kind,
            elo0=e0,
            elo1=e1,
            alpha=a,
            beta=b,
            lower=test.lower,
            upper=test.upper,
            max_games=100,
        ),
        results=rows,
        summary=summarize(test, finished=test.decision is not None),
    )


P = Path("sprt/reports/x.json")


def test_no_base_lock_passes():
    assert check(None, lock(), []).ok


def test_no_change_needs_no_report():
    v = check(lock(), lock(), [])
    assert v.ok and "no probe" in v.lines[0]


def test_a_changed_agent_without_a_report_fails():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    v = check(lock(), head, [])
    assert not v.ok and any("agent `direct`" in line for line in v.lines)


def test_a_passing_non_regression_report_clears_the_change():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0", ref="origin/main")
    assert r.summary.decision == "H1"
    assert check(lock(), head, [(P, r)]).ok


def test_one_report_covers_every_changed_probe_of_that_agent():
    head = lock(
        direct={"agent": "direct", "args": [], "fingerprint": "d1"},
        direct__turn_log={"agent": "direct", "args": ["--turn-log"], "fingerprint": "t1"},
    )
    r = report("direct+turn_log", "t1", "direct+turn_log", "t0")
    assert check(lock(), head, [(P, r)]).ok


def test_each_changed_agent_needs_its_own_report():
    head = lock(
        direct={"agent": "direct", "args": [], "fingerprint": "d1"},
        greedy={"agent": "greedy", "args": [], "fingerprint": "g1"},
    )
    v = check(lock(), head, [(P, report("direct", "d1", "direct", "d0"))])
    assert not v.ok and any("agent `greedy`" in line for line in v.lines)


def test_a_report_on_stale_code_does_not_count():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d2"})
    assert not check(lock(), head, [(P, report("direct", "d1", "direct", "d0"))]).ok


def test_the_base_side_must_be_the_old_behaviour():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    wrong = report("direct", "d1", "direct", "d1")  # new code against itself
    assert not check(lock(), head, [(P, wrong)]).ok


def test_a_regression_fails_the_gate():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0", games=("loss",) * 20)
    assert r.summary.decision == "H0"
    assert not check(lock(), head, [(P, r)]).ok


def test_an_undecided_report_fails_the_gate():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0", games=("win", "loss"))
    assert r.summary.decision is None
    assert not check(lock(), head, [(P, r)]).ok


def test_a_test_looser_than_the_policy_does_not_count():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0", e0=-400.0, e1=0.0)
    assert policy_problems(r)
    assert not check(lock(), head, [(P, r)]).ok


def test_a_report_with_a_step_capped_game_does_not_count():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0")
    assert check(lock(), head, [(P, r)]).ok  # rows without an end reason (older reports) count
    rows = [r.results[0].model_copy(update={"base_ended": "step_limit", "base_turns": 3})]
    capped = r.model_copy(update={"results": rows + r.results[1:], "games": {"max_steps": 100}})
    v = check(lock(), head, [(P, capped)])
    assert not v.ok
    cap = "game 1: the base side stopped at the step cap (100 steps) after 3 turns"
    assert any(cap in line for line in v.lines)


def test_a_report_with_too_many_forced_turn_ends_does_not_count():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0")

    def forced(new, base):  # every game: 10 turns a side, this many ended by the runner
        rows = [
            row.model_copy(
                update={"new_turns": 10, "new_forced": new, "base_turns": 10, "base_forced": base}
            )
            for row in r.results
        ]
        return r.model_copy(update={"results": rows})

    assert check(lock(), head, [(P, forced(1, 1))]).ok  # 8 of 80 turns, 10%: allowed
    v = check(lock(), head, [(P, forced(2, 1))])
    assert not v.ok
    assert any("the runner ended 12 of the report's 80 turns (15%)" in line for line in v.lines)


def test_a_forged_report_does_not_count():
    head = lock(direct={"agent": "direct", "args": [], "fingerprint": "d1"})
    r = report("direct", "d1", "direct", "d0", games=("win", "loss"))
    forged = r.model_copy(update={"summary": r.summary.model_copy(update={"decision": "H1"})})
    assert not check(lock(), head, [(P, forged)]).ok


ADDED = {"agent": "direct", "args": ["--turn-log", "--diary"], "fingerprint": "x1"}


def test_a_new_probe_needs_an_ablation_report():
    head = lock(**{"direct__turn_log__diary": ADDED})
    assert not check(lock(), head, []).ok


def test_a_conclusive_ablation_clears_a_new_probe_even_without_a_gain():
    head = lock(**{"direct__turn_log__diary": ADDED})
    r = report("direct+turn_log+diary", "x1", "direct+turn_log", "t0", kind="ablation")
    assert r.summary.decision == "H0"  # six draws: no sign of a 200 Elo gain
    v = check(lock(), head, [(P, r)])
    assert v.ok and any("H0" in line for line in v.lines)


def test_an_ablation_must_be_against_a_smaller_probe_of_the_same_agent():
    head = lock(**{"direct__turn_log__diary": ADDED})
    wrong_agent = report("direct+turn_log+diary", "x1", "greedy", "g0", kind="ablation")
    not_subset = report(
        "direct+turn_log+diary", "x1", "direct+turn_log+diary", "x1", kind="ablation"
    )
    for r in (wrong_agent, not_subset):
        assert not check(lock(), head, [(P, r)]).ok


PLAN = {"agent": "turnplan", "args": [], "fingerprint": "p1"}
PLAN_K = {"agent": "turnplan", "args": ["--candidates", "3"], "fingerprint": "k1"}


def test_a_new_agent_is_measured_against_an_agent_the_base_has():
    head = lock(turnplan=PLAN)
    assert not check(lock(), head, []).ok
    r = report("turnplan", "p1", "direct", "d0", kind="ablation")
    v = check(lock(), head, [(P, r)])
    assert v.ok and any("new agent `turnplan`" in line and "`direct`" in line for line in v.lines)


def test_a_new_agent_report_must_be_conclusive_and_current():
    head = lock(turnplan=PLAN)
    undecided = report("turnplan", "p1", "direct", "d0", kind="ablation", games=("win", "loss"))
    stale_new = report("turnplan", "p0", "direct", "d0", kind="ablation")
    stale_base = report("turnplan", "p1", "direct", "d9", kind="ablation")
    not_ablation = report("turnplan", "p1", "direct", "d0", kind="gainer")
    for r in (undecided, stale_new, stale_base, not_ablation):
        assert not check(lock(), head, [(P, r)]).ok


def test_a_new_agent_cannot_stand_against_itself_another_new_agent_or_the_engine():
    head = lock(turnplan=PLAN, turnplan__candidates=PLAN_K, mastaba=dict(PLAN, agent="mastaba"))
    for base, fp in (("turnplan+candidates", "k1"), ("mastaba", "p1"), ("engine", "e0")):
        r = report("turnplan", "p1", base, fp, kind="ablation")
        v = check(lock(), head, [(P, r)])
        assert any("new probe `turnplan` has no" in line for line in v.lines), base


def test_a_new_agents_flagged_probe_is_ablated_against_its_own_smaller_probe():
    head = lock(turnplan=PLAN, turnplan__candidates=PLAN_K)
    first = report("turnplan", "p1", "direct", "d0", kind="ablation")
    good = report("turnplan+candidates", "k1", "turnplan", "p1", kind="ablation")
    wrong = report("turnplan+candidates", "k1", "direct", "d0", kind="ablation")
    assert check(lock(), head, [(P, first), (P, good)]).ok
    assert not check(lock(), head, [(P, first), (P, wrong)]).ok


def test_a_new_probe_of_a_known_agent_still_needs_its_own_agent():
    head = lock(greedy__x={"agent": "greedy", "args": ["--x"], "fingerprint": "x2"})
    assert not check(
        lock(), head, [(P, report("greedy+x", "x2", "direct", "d0", kind="ablation"))]
    ).ok
    assert check(lock(), head, [(P, report("greedy+x", "x2", "greedy", "g0", kind="ablation"))]).ok


def test_removed_probes_need_nothing():
    v = check(lock(), lock(greedy=None), [])
    assert v.ok and any("removed" in line for line in v.lines)


ENGINE_MOVED = {"agent": "engine", "args": [], "fingerprint": "e1"}
AGENTS_MOVED = {
    "greedy": {"agent": "greedy", "args": [], "fingerprint": "g1"},
    "direct": {"agent": "direct", "args": [], "fingerprint": "d1"},
}


def test_an_engine_change_alone_needs_no_sprt_even_though_agents_moved():
    head = lock(engine=ENGINE_MOVED, **AGENTS_MOVED)
    v = check(lock(), head, [], ["src/napoleon/fake/game.py", "tests/test_formal_engine.py"])
    assert v.ok and "engine changed" in v.lines[0] and "`greedy`" in v.lines[0]


def test_an_engine_change_with_agent_code_fails():
    head = lock(engine=ENGINE_MOVED, **AGENTS_MOVED)
    files = ["src/napoleon/fake/game.py", "src/napoleon/agents/greedy.py"]
    v = check(lock(), head, [], files)
    assert not v.ok and "agents/greedy.py" in v.lines[0]


def test_an_engine_change_with_a_new_probe_fails():
    head = lock(engine=ENGINE_MOVED, **{"direct__turn_log__diary": ADDED})
    assert not check(lock(), head, [], ["src/napoleon/fake/game.py"]).ok


def test_an_engine_change_needs_the_changed_files():
    assert not check(lock(), lock(engine=ENGINE_MOVED), []).ok


ENGINE_AND_AGENT = ["src/napoleon/fake/game.py", "src/napoleon/agents/greedy.py"]


def waived(base, head, reason="a new mechanic changes the game and its agents together"):
    def prints(lk):
        return {n: e["fingerprint"] for n, e in lk.items()}

    w = Waiver(created_at="now", reason=reason, base=prints(base), head=prints(head))
    return [(Path("sprt/waivers/w.json"), w)]


def test_a_waiver_clears_the_engine_change_it_names():
    head = lock(engine=ENGINE_MOVED, **AGENTS_MOVED)
    v = check(lock(), head, [], ENGINE_AND_AGENT, waived(lock(), head))
    assert v.ok and "WAIVED" in v.lines[0] and "a new mechanic" in v.lines[0]


def test_a_waiver_stops_counting_once_a_fingerprint_moves():
    head = lock(engine=ENGINE_MOVED, **AGENTS_MOVED)
    later = lock(
        engine=ENGINE_MOVED, **{**AGENTS_MOVED, "greedy": {**BASE["greedy"], "fingerprint": "g2"}}
    )
    assert not check(lock(), later, [], ENGINE_AND_AGENT, waived(lock(), head)).ok


def test_a_waiver_does_not_clear_an_agent_change_on_an_unchanged_game():
    head = lock(**AGENTS_MOVED)
    files = ["src/napoleon/agents/greedy.py"]
    assert not check(lock(), head, [], files, waived(lock(), head)).ok


def test_write_waiver_records_both_locks_and_needs_an_engine_change(tmp_path, monkeypatch):
    head = lock(engine=ENGINE_MOVED, **AGENTS_MOVED)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sprt").mkdir()
    (tmp_path / "sprt/fingerprints.json").write_text(
        json.dumps({"format": "napoleon-fingerprints", "probes": head})
    )
    monkeypatch.setattr(
        gate, "fingerprints", lambda: {n: e["fingerprint"] for n, e in head.items()}
    )
    monkeypatch.setattr(gate, "base_lock", lambda ref: lock())
    path = write_waiver("origin/main", "why")
    w = Waiver.model_validate_json(path.read_text())
    assert path.name == "engine-e1.json" and w.base["engine"] == "e0" and w.head["greedy"] == "g1"
    monkeypatch.setattr(gate, "base_lock", lambda ref: head)
    with pytest.raises(ValueError, match="engine did not change"):
        write_waiver("origin/main", "why")


fps = st.sampled_from(["a", "b", "c"])


@given(
    st.dictionaries(st.sampled_from(sorted(BASE)), fps),
    st.dictionaries(st.sampled_from(sorted(BASE)), fps),
)
def test_with_no_reports_the_gate_passes_iff_no_probe_changed_or_was_added(old, new):
    old.pop("engine", None)
    new.pop("engine", None)  # an engine change has its own rule, tested above
    base = {n: {**BASE[n], "fingerprint": fp} for n, fp in old.items()}
    head = {n: {**BASE[n], "fingerprint": fp} for n, fp in new.items()}
    moved = any(n not in base or base[n]["fingerprint"] != head[n]["fingerprint"] for n in head)
    assert check(base, head, []).ok == (not moved)


def test_policy_bounds():
    assert policy_problems(report("direct", "d1", "direct", "d0")) == []
    assert policy_problems(report("direct", "d1", "direct", "d0", a=0.2))
    assert policy_problems(report("direct", "d1", "direct", "d0", e0=-10.0, e1=MAX_WIDTH))
    assert policy_problems(report("direct", "d1", "direct", "d0", kind="gainer", e0=-5.0, e1=100.0))


def test_base_lock_reads_a_commit_and_returns_none_without_one(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.email=a@b", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "a")
    import os

    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert base_lock("HEAD") is None
        (tmp_path / "sprt").mkdir()
        (tmp_path / "sprt/fingerprints.json").write_text(
            '{"format": "napoleon-fingerprints", "probes": {"greedy": {"agent": "greedy", '
            '"args": [], "fingerprint": "g0"}}}'
        )
        git("add", "-A")
        git("-c", "user.email=a@b", "-c", "user.name=t", "commit", "-q", "-m", "b")
        assert base_lock("HEAD") == {"greedy": {"agent": "greedy", "args": [], "fingerprint": "g0"}}
    finally:
        os.chdir(old)
